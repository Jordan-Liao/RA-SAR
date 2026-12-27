"""Source-only Stage 2A-1 measurements and shared counterfactual records."""
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import io, optimize

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "stage0r_replication"
REF = OLD / "00b_stage0r_replication.py"
POL = ("HH", "HV", "VH", "VV")
FAMILIES = ("diffuse", "directional", "real_bg")
SEED = 20261127
QUANTILES = [5, 10, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 100]
yy, xx = np.mgrid[:128, :128].astype(np.float32)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if sha(REF) != "e0dc20d4deaa9079e988401001373f45a4a7f7134b19f81220aaefb26fb99649":
    raise RuntimeError("Archived 0R implementation differs from its recorded hash")
spec = importlib.util.spec_from_file_location("stage0r", REF)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
PAIR_I, PAIR_J = base.build_pair_template(12)
assert len(PAIR_I) == 340


def load_fields(rec, pols=POL):
    path = base.AUDIT.record_read(Path(rec["xml_path"]).with_suffix(".mat"))
    fields = io.loadmat(str(path), variable_names=["data_" + p.lower() for p in pols])
    result = [fields["data_" + p.lower()] for p in pols]
    if not all(x.shape == (128, 128) and np.iscomplexobj(x) and np.isfinite(x).all() for x in result):
        raise ValueError(f"Invalid complex field: {path}")
    return result


def geometry(rec):
    sy = rec["r_res_m"] / (.15 * np.cos(np.deg2rad(rec["dep"])))
    sx = rec["cr_res_m"] / .15
    return sy, sx


def sample_map(rec, shift=(0, 0)):
    sy, sx = geometry(rec)
    dy, dx = shift
    mx = (xx - 63.5 - dx) / sx + 63.5
    my = (yy - 63.5 - dy) / sy + 63.5
    good = (mx >= 0) & (mx <= 127) & (my >= 0) & (my <= 127)
    return mx, my, good


def project(amp, maps):
    mx, my, good = maps
    image = cv2.remap(np.asarray(amp, dtype=np.float32), mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    image[~good] = 0
    return image


def curve(x, pars):
    a, gamma = pars
    return np.clip(255 * a * np.power(np.maximum(x, 0), gamma), 0, 255)


def fit_curve(x, y):
    x, y = x.ravel(), y.ravel()
    pivot = float(np.median(x[x > 0]))
    scaled = np.maximum(x / pivot, 0)
    def loss(z):
        return np.mean(np.abs(curve(scaled, (np.exp(z[0]), np.exp(z[1]))) - y))
    candidates = []
    for gamma in (.65, 1.0):
        z0 = [np.log(max(1., np.median(y)) / 255.), np.log(gamma)]
        candidates.append(optimize.minimize(loss, z0, method="Nelder-Mead",
                          options={"maxiter": 700, "xatol": 1e-8, "fatol": 1e-8}))
    best = min(candidates, key=lambda res: res.fun)
    intercept, gamma = np.exp(best.x)
    return float(intercept / pivot**gamma), float(gamma)


def radiometry(ms, out):
    tif_by_key = {}
    for r in ms["tif_records"]:
        k = (r["cls"], r["scene"], r["band"], r["dep"], r["az"], r["pol"])
        if k in tif_by_key:
            raise ValueError(f"Duplicate TIFF metadata: {k}")
        tif_by_key[k] = r
    keys = ms["one_to_one_keys"]
    if len(tif_by_key) != 4 * len(keys) or any(k + (p,) not in tif_by_key for k in keys for p in POL):
        raise ValueError("Incomplete polarization matching")
    blocks = {}
    fits = {}
    for role in ("train", "test"):
        rows = [(k, ms["mat_map"][k][0]) for k in keys if k[1:] in ms[role + "_acqs"]]
        inputs, targets, groups = [], [], []
        for i, (k, rec) in enumerate(rows):
            fields = load_fields(rec)
            maps = sample_map(rec)
            for p, field in zip(POL, fields):
                tif = base.load_tif_u8(tif_by_key[k + (p,)]["xml_path"])
                x = project(np.abs(field), maps)[maps[2]]
                inputs.append(np.percentile(x, QUANTILES))
                targets.append(np.percentile(tif, QUANTILES))
                groups.append((k[2], k[3], p))
            if (i + 1) % 600 == 0:
                print("M4", role, i + 1, "/", len(rows), flush=True)
        x, y = np.asarray(inputs), np.asarray(targets)
        unique = sorted(set(groups))
        masks = {g: np.array([k == g for k in groups]) for g in unique}
        if role == "train":
            fits = {g: fit_curve(x[m], y[m]) for g, m in masks.items()}
            save_json(out / "m4_train_fits.json", {"|".join(map(str, k)): v for k, v in fits.items()})
        custom = np.zeros_like(y)
        transfer = np.zeros_like(y)
        for g, mask in masks.items():
            custom[mask] = curve(x[mask], fits[g])
            transfer[mask] = curve(x[mask], fits[(g[0], g[1], "HH")])
        def stats(mask):
            mae = float(np.abs(custom[mask] - y[mask]).mean())
            hh = float(np.abs(transfer[mask] - y[mask]).mean())
            return dict(n=int(mask.sum()), qmae=mae, hh_transfer_qmae=hh,
                        hh_minus_per_pol=hh - mae, relative_reduction=(hh - mae) / max(hh, 1e-12))
        blocks[role] = {"keys": len(rows), "acquisitions": len({k[1:] for k, _ in rows}),
                        "per_pol": {p: stats(np.array([g[-1] == p for g in groups])) for p in POL},
                        "strata": {"|".join(map(str, g)): stats(m) for g, m in masks.items()}}
    save_json(out / "m4_audit.json", {"quantiles": QUANTILES, "matched_images": len(tif_by_key), **blocks})
    print("M4 source test:", blocks["test"]["per_pol"], flush=True)
    return fits


def field_noise(S, rec, family, rng, donor, clean):
    if clean:
        return 0.
    scale = max(float(np.percentile(np.abs(S), 95)), 1e-12)
    if family == "real_bg":
        return donor * (scale * np.exp(rng.uniform(np.log(.05), np.log(.75))) /
                        max(float(np.percentile(np.abs(donor), 95)), 1e-12))
    lo, hi = (.03, .60) if family == "diffuse" else (.02, .22)
    N = (rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape)) * (
        scale * np.exp(rng.uniform(np.log(lo), np.log(hi))) / np.sqrt(2.))
    if family == "directional":
        sy, sx = geometry(rec)
        gx, gy = (xx - 63.5) * sx + 63.5, (yy - 63.5) * sy + 63.5
        for _ in range(rng.integers(1, 4)):
            side = rng.integers(4)
            u, v = (gx, gy) if side < 2 else (gy, gx)
            low, high = ((max(1., u.min()), 15.) if side % 2 == 0 else (113., min(126., u.max())))
            u0, v0 = rng.uniform(low, high), rng.uniform(19., 109.)
            w, decay, freq = rng.uniform(3.5, 9.), rng.uniform(18., 45.), rng.uniform(.3, 1.2)
            ridge = np.sinc((v - v0) / w) * np.exp(-.5 * ((v - v0) / (2.2*w))**2)
            phase = rng.uniform(0., 2*np.pi) + freq * (u - u0)
            N += scale * np.exp(rng.uniform(np.log(.45), np.log(2.4))) * ridge * np.exp(1j*phase) / np.sqrt(1 + np.abs(u - u0) / decay)
    return N


def donor_slices(rec):
    x, y, X, Y = rec["box"]
    strips = [(y-6, np.s_[:y-6, :]), (128-Y-7, np.s_[Y+7:, :]),
              (x-6, np.s_[:, :x-6]), (128-X-7, np.s_[:, X+7:])]
    return [region for width, region in strips if width >= 8]


def donor_background(field, rec, rng):
    strips = donor_slices(rec)
    a = field[strips[rng.integers(len(strips))]]
    assert min(a.shape) >= 8
    # Reflection operates on measured background pixels only.
    tiled = np.pad(a, ((128, 128), (128, 128)), mode="reflect")
    y0, x0 = (rng.integers(0, n - 127) for n in tiled.shape)
    return tiled[y0:y0+128, x0:x0+128]


def cell_array(im):
    return im[16:112, 16:112].reshape(8, 12, 8, 12).transpose(0, 2, 1, 3).reshape(64, 144)


def summary(rows, valid, quantiles=(.1,.25,.5,.75,.9)):
    """Per-row mean, SD, max and linearly interpolated valid-only quantiles."""
    n = valid.sum(axis=1)
    safe = np.maximum(n, 1)
    a = np.where(valid, rows, 0.)
    mean = a.sum(axis=1) / safe
    var = np.maximum(0., (a*a).sum(axis=1) / safe - mean**2)
    sorted_rows = np.sort(np.where(valid, rows, np.inf), axis=1)
    idx = (safe[:, None] - 1) * np.asarray(quantiles)
    l, h = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    sr = np.arange(len(n))[:, None]
    sorted_rows[n == 0] = 0
    q = sorted_rows[sr,l] + (sorted_rows[sr,h]-sorted_rows[sr,l])*(idx-l)
    return np.column_stack([mean, np.sqrt(var), sorted_rows[np.arange(len(n)),safe-1], q])


def strip_features(y, valid):
    row_data, row_mask = y[16:112], valid[16:112]
    col_data, col_mask = y[:,16:112].T, valid[:,16:112].T
    def sides(a,m):
        items = []
        for band in (slice(0,16),slice(112,128),slice(4,16),slice(112,124)):
            v = a[:,band].reshape(8,-1)
            good = m[:,band].reshape(8,-1)
            items.append(summary(v, good, (.75,.9)))
        return items
    rs, cs = sides(row_data,row_mask), sides(col_data,col_mask)
    # Gate input derived exclusively from exterior strips of the encoded chip.
    gates = []
    for dim in (rs,cs):
        s = np.maximum(dim[0],dim[1])[:, -1]
        gates.extend([s.std(), s.max() - np.median(s), s.max()/(np.median(s)+.02)])
    gate = np.array(gates)
    rr, cc = np.indices((8,8)); rr, cc = rr.ravel(), cc.ravel()
    def ext(br,bc):
        def blend(v, b, position):
            w = position[:,None]/7.
            return np.hstack([(1-w)*v[0][b]+w*v[1][b],(1-w)*v[2][b]+w*v[3][b],
                              np.maximum(v[0][b],v[1][b])])
        return np.hstack([blend(rs,br,cc),blend(cs,bc,rr)])
    return ext(rr,cc), ext((rr+4)%8,(cc+4)%8), np.tile(gate,(64,1))


def features(y0, y1, valid):
    obs = y1.astype(np.float64)/255.
    a, b, m = cell_array(y0).astype(int), cell_array(y1).astype(int), cell_array(valid)
    d0, d1 = a[:,PAIR_I]-a[:,PAIR_J], b[:,PAIR_I]-b[:,PAIR_J]
    good = m[:,PAIR_I] & m[:,PAIR_J]
    w = good.sum(axis=1)
    if w.min() <= 0: raise ValueError("Empty cell")
    sign = np.sign(d0)*np.sign(d1)
    labels = np.column_stack([((sign==v)&good).sum(axis=1)/w for v in (1,-1,0)])
    tie = ((d1==0)&good).sum(axis=1)/w
    assert np.all(tie <= labels[:,2]+1e-10)
    rr,cc = np.indices((8,8))
    local = np.column_stack([summary(b/255.,m), summary(np.abs(d1)/255.,good),tie,
                             ((b==255)&m).sum(axis=1)/m.sum(axis=1),
                             ((b<=1)&m).sum(axis=1)/m.sum(axis=1),rr.ravel()/7,cc.ravel()/7])
    outer = valid.copy()
    outer[16:112,16:112] = False
    glob = []
    for support in (outer,valid):
        vals = obs[support]
        glob.extend([vals.mean(),vals.std(),*np.percentile(vals,[10,25,50,75,90,95,99]),
                     np.mean(vals==1.),np.mean(vals<=1/255.)])
    aligned, displaced, gate = strip_features(obs, valid)
    return [np.column_stack([local,np.tile(glob,(64,1))]), aligned, displaced, gate, labels, w]


def make_dataset(ms, fits, split, out, m8):
    role = {"train":0,"val":1,"test":2}[split]
    rng = np.random.default_rng(SEED+1000+role)
    keys = base.stratified_sample_keys(ms["one_to_one_keys"],ms[split+"_acqs"],
                                       (672,120,180)[role],rng)
    families = np.resize(np.arange(3),len(keys))
    rng.shuffle(families)
    donor_pool = [k for k in ms["one_to_one_keys"] if k[1:] in ms[split+"_acqs"]]
    records, manifest = [], []
    for i,k in enumerate(keys):
        rec = ms["mat_map"][k][0]
        fields = load_fields(rec)
        for f in ([families[i]] if split == "train" else range(3)):
            fam = FAMILIES[f]
            seed = int(rng.integers(2**31))
            g = np.random.default_rng(seed)
            clean, agc = (g.random()<.15), (g.random()<.5)
            shift = tuple(g.integers(-8,9,2)) if split=="train" else (0,0)
            maps = sample_map(rec,shift)
            donor_key, donor_fields = None,None
            rejected_geometry = 0
            if fam=="real_bg" and not clean:
                while True:
                    donor_key = donor_pool[g.integers(len(donor_pool))]
                    if donor_key[1:]==k[1:]:continue
                    donor_rec=ms["mat_map"][donor_key][0]
                    if donor_slices(donor_rec):break
                    rejected_geometry += 1
                donor_fields=load_fields(donor_rec)
            manifest.append(dict(key=k,family=fam,seed=seed,donor=donor_key,
                                 clean=bool(clean),m8=bool(agc),shift=list(map(int,shift)),
                                 donor_geometry_rejections=rejected_geometry))
            for p_idx,(pol,S) in enumerate(zip(POL,fields)):
                donor = donor_background(donor_fields[p_idx],donor_rec,g) if donor_fields is not None else None
                N = field_noise(S,rec,fam,g,donor,clean)
                theta = g.uniform(0,2*np.pi)
                ref = project(np.abs(S),maps)
                img = project(np.abs(S + np.exp(1j*theta)*N),maps)
                if agc:
                    def encode(v):
                        den = max(float(np.percentile(v[maps[2]],m8["q_pct"])),1e-12)
                        return np.clip(np.rint(255*(v/den)**m8["gamma"]),0,255).astype(np.uint8)
                else:
                    pars = fits[(k[2],k[3],pol)]
                    def encode(v):return base.encode_m4_fixed(v,*pars)
                y0,y1=encode(ref),encode(img)
                row = features(y0,y1,maps[2])
                if i == 0:
                    other = y1.copy()
                    other[16:112,16:112] = 255-other[16:112,16:112]
                    for expected,changed in zip(row[1:4],strip_features(other.astype(float)/255.,maps[2])):
                        np.testing.assert_array_equal(expected,changed)
                records.append([*row,np.full(64,f),np.full(64,p_idx),
                                np.full(64,"|".join(map(str,k[1:])))])
        if (i+1)%100==0:print("cloud features",split,i+1,"/",len(keys),flush=True)
    save_json(out/(split+"_realizations.json"),manifest)
    arrays = [np.concatenate(col) for col in zip(*records)]
    return dict(zip(("lg","ea","ed","gate","y","w","family","pol","group"),arrays))

