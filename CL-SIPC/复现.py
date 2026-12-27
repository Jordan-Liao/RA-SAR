#!/usr/bin/env python3
"""车辆 CL-SIPC 复现入口。原始代码只读；每次实验写入独立目录。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent
S7 = "stage7_final_source_locked_20261128"
S5 = "stage5_full_3stage_hmt_20261128"
S2E = "stage2e_cloudhead_v2_20261127"
B2_SHA = "9184a3a37a91b06e87f1111243c822be647a4e07a79756f93363bfb640842f53"
DEFAULT_DATA = "/myfile/dataset/ATRNet-STAR/Ground_Range/Amplitude_8bit/amplitude/EOC_scene"
DEFAULT_COMPLEX = "/myfile/dataset/COMPLEX_PROB_BODY_P0S_20261110/02_data/eoc_complex/train"
DEFAULT_MODEL = "/myfile/mycode/eoc_saratrx/SARatrX"
DEFAULT_PRETRAIN_600 = "/myfile/pretrain/SARATR-X/weight/186K_notest/checkpoint-600.pth"

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def disk_path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(Path("/myfile")):
        raise RuntimeError(f"路径不在 /myfile: {p}")
    return p

def mount_check(path):
    p = disk_path(path)
    res = subprocess.check_output(["findmnt", "-n", "-T", str(p), "-o", "TARGET,SOURCE"], text=True)
    if not res.split() or res.split()[0] != "/myfile" or "JuiceFS:myjfs" not in res:
        raise RuntimeError(f"挂载不符: {p}: {res.strip()}")
    return p

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"原始版本与移植规则不一致: {old[:100]}")
    return text.replace(old, new, 1)

def port_code(tree, cfg):
    # 原始脚本的路径常量在运行副本中改为 Linux 路径。
    # stage0r 中的访问审计仍然只允许源域训练目录。
    orig = tree / "stage0r_replication/00b_stage0r_replication.py"
    original_sha = sha(orig)
    assert original_sha == "e0dc20d4deaa9079e988401001373f45a4a7f7134b19f81220aaefb26fb99649"
    base = orig.read_text(encoding="utf-8")
    base = re.sub(r"^ROOT_DATA = .*", lambda _: f"ROOT_DATA = pathlib.Path({str(__import__('pathlib').PurePosixPath(cfg['amplitude']).parent)!r})", base, flags=re.M)
    base = re.sub(r"^TIF_TRAIN_DIR = .*", lambda _: f"TIF_TRAIN_DIR = pathlib.Path({(cfg['amplitude'] + '/train')!r})", base, flags=re.M)
    base = re.sub(r"^MAT_TRAIN_DIR = .*", lambda _: f"MAT_TRAIN_DIR = pathlib.Path({cfg['complex_train']!r})", base, flags=re.M)
    base = re.sub(r"^OUT_DIR = .*", lambda _: "OUT_DIR = pathlib.Path(__file__).resolve().parent", base, flags=re.M)
    base = replace_once(
        base,
        r'"command": f"E:\\projectincollege\\anaconda\\envs\\sar\\python.exe {script_path}"',
        '"command": f"{__import__(\'sys\').executable} {script_path}"',
    )
    orig.write_text(base, encoding="utf-8")
    stage = tree / "stage2_atr"
    mappings = {
        r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX": cfg["model"],
        r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene": cfg["amplitude"],
        r"F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr": stage.as_posix(),
        r"F:\sar_working\NEW_WORK_EVIDENCE_20261102\bridge_old98_s327632934_last.pth": cfg["backbone"],
        r"F:\sar_working\checkpoint-600.pth": DEFAULT_PRETRAIN_600,
    }
    for f in sorted(stage.rglob("*.py")):
        t = f.read_text(encoding="utf-8")
        # paths in executable literals, including nested Windows separators.
        for old, new in sorted(mappings.items(), key=lambda kv: -len(kv[0])):
            if old in t:
                t=t.replace(old,new)
        t = t.replace(
            'PRETRAIN_600 = SARATRX_ROOT / "model" / "checkpoint-600.pth"',
            f"PRETRAIN_600 = Path({DEFAULT_PRETRAIN_600!r})",
        )
        # path suffixes of stage directories, after replacement.
        t=re.sub(r'(Path\(r?"[^"\n]*?)(\\stage[0-9][^"\n]*?")', lambda m:m.group(1)+m.group(2).replace("\\","/"), t)
        t=re.sub(r'^OUT_DIR = Path\(r?"[^"\n]*stage7_final_source_locked_20261128"\)', "OUT_DIR = Path(__file__).resolve().parent", t, flags=re.M)
        if f.name=="stage2a1_data.py":
            t=replace_once(t,original_sha,sha(orig))
        if f.name=="stage5_full_3stage_hmt.py":
            t=replace_once(t,"    # Free source RAM before loading full 77,791 real target chips","    return  # 复现入口仅执行源域训练，评估另行启动。\n\n    # Free source RAM before loading full 77,791 real target chips")
        if f.name=="stage7a_amendment_and_falsification.py":
            old='    assert orig_man_sha.startswith("9919d07a74c88964") and orig_man_sha.endswith("acfde9b6"), f"Unexpected manifest SHA: {orig_man_sha}"'
            t=replace_once(t,old,'    assert orig_man_sha == __import__("os").environ["CLSIPC_PARENT_SHA"], "Source manifest SHA mismatch"')
        compile(t,str(f),"exec")
        f.write_text(t,encoding="utf-8")
    compile(base,str(orig),"exec")

def env_for(run):
    env=dict(os.environ)
    for k, sub in {"HOME":"home","TMPDIR":"tmp","TMP":"tmp","TEMP":"tmp","XDG_CACHE_HOME":"cache/xdg","XDG_CONFIG_HOME":"cache/config","XDG_DATA_HOME":"cache/data","PIP_CACHE_DIR":"cache/pip","CONDA_PKGS_DIRS":"cache/conda","HF_HOME":"cache/hf","TORCH_HOME":"cache/torch","TORCH_EXTENSIONS_DIR":"cache/extensions","TRITON_CACHE_DIR":"cache/triton","CUDA_CACHE_PATH":"cache/cuda","NUMBA_CACHE_DIR":"cache/numba","MPLCONFIGDIR":"cache/mpl","IPYTHONDIR":"cache/ipython","JUPYTER_CONFIG_DIR":"cache/jupyter","PYTHONPYCACHEPREFIX":"cache/pyc"}.items():
        dst=run/sub;dst.mkdir(parents=True,exist_ok=True);env[k]=str(dst)
    env["PYTHONDONTWRITEBYTECODE"]="1"
    env["MPLBACKEND"]="Agg"
    return env

def launch(run, path=None, content=None, extra=None, name=None):
    env=env_for(run)
    if extra:env.update(extra)
    cmd=[sys.executable,"-B","-u"]+([str(path)] if path else ["-c",content])
    log=run/"日志";log.mkdir(exist_ok=True)
    f=log/((name or Path(path).stem)+".log")
    if f.exists():raise RuntimeError(f"日志已存在，请保留旧实验后新建运行目录: {f}")
    with f.open("x",encoding="utf-8") as out:
        rc=subprocess.run(cmd,cwd=str(run),env=env,stdout=out,stderr=subprocess.STDOUT).returncode
    if rc:raise RuntimeError(f"运行失败 {rc}: {f}")

def guard(run,args):
    mount_check(run)
    if os.geteuid()==0 or not re.search(r"^NoNewPrivs:\s+1$",Path("/proc/self/status").read_text(),re.M):
        raise RuntimeError("训练与评估需在非 root、NoNewPrivs=1 环境中执行（例如 setpriv --reuid=1013 --regid=1013 --clear-groups --no-new-privs）")
    if not os.access(run, os.W_OK):
        raise RuntimeError(f"当前用户对运行目录无写权限，请确保 prepare 与运行使用同一非 root 身份: {run}")
    opts=subprocess.check_output(["findmnt","-n","-T","/","-o","OPTIONS"],text=True).strip().split(",")
    if "ro" not in opts:
        if not args.authorization: raise RuntimeError("根盘非只读。须先完成项目专项授权及应用护栏；不自动启动。")
        a=json.loads(disk_path(args.authorization).read_text(encoding="utf-8"))
        if a.get("scope") not in ("CL-SIPC车辆训练","CL-SIPC车辆评估","CL-SIPC车辆训练与评估") or not a.get("user_override"):
            raise RuntimeError("专项授权记录范围不符")
        if str(run)!=a.get("run_dir"):raise RuntimeError("专项授权运行目录不符")
        if args.action=="train" and a["scope"]=="CL-SIPC车辆评估": raise RuntimeError("授权仅用于评估")
        if args.action=="eval" and a["scope"]=="CL-SIPC车辆训练": raise RuntimeError("授权仅用于训练")

def check_frozen(stage):
    p=stage/S7/"stage7_pre_target_freeze_manifest.json"
    m=json.loads(p.read_text(encoding="utf-8"))
    assert m["source_access_audit"]["total_target_reads"]==0
    assert sha(stage/S7/"b_clut_pure_source_40d.npy")==m["b_clut_sha256"]
    q=stage/S7/"stage7_pre_target_amendment_manifest.json"
    if q.exists():
        a=json.loads(q.read_text(encoding="utf-8"))
        assert a["parent_manifest_sha256"]==sha(p) and a["source_access_audit"]["total_target_reads"]==0
    return sha(p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["prepare","train","eval"])
    ap.add_argument("run",help="独立 /myfile/projects 下的运行目录")
    ap.add_argument("--amplitude",default=DEFAULT_DATA)
    ap.add_argument("--complex-train",default=DEFAULT_COMPLEX,help="复数源域 train 目录")
    ap.add_argument("--model",default=DEFAULT_MODEL)
    ap.add_argument("--backbone",default=str(PROJECT/"权重/Lean_R4.pth"))
    ap.add_argument("--frozen",action="store_true",help="prepare 时使用论文归档权重，只复测")
    ap.add_argument("--authorization",help="当根盘可写时使用本次专项授权记录")
    args=ap.parse_args()
    run=disk_path(args.run)
    if args.action=="prepare":
        if os.geteuid()==0:
            raise RuntimeError("请勿以 root 执行 prepare（避免运行目录归 root 所有导致后续非 root 无法写入）；请改用非 root，例如 setpriv --reuid=1013 --regid=1013 --clear-groups --no-new-privs")
        if run.exists():raise RuntimeError("运行目录已存在，请使用新目录")
        mount_check(run.parent)
        cfg={k:str(mount_check(v)) for k,v in {"amplitude":args.amplitude,"complex_train":args.complex_train,"model":args.model,"backbone":args.backbone}.items()}
        if not (Path(cfg["amplitude"])/"train").is_dir() or Path(cfg["complex_train"]).name!="train" or not (Path(cfg["model"])/"model/HiVit.py").is_file():raise RuntimeError("数据或 HiViT 路径不符")
        if sha(cfg["backbone"])!=B2_SHA:raise RuntimeError("Lean R4 权重 SHA-256 不符")
        run.mkdir()
        tree=run/"代码"
        shutil.copytree(PROJECT/"代码",tree,ignore=shutil.ignore_patterns("历史骨干"))
        port_code(tree,cfg)
        if args.frozen:
            shutil.copytree(PROJECT/"权重/车辆/stage2_atr",tree/"stage2_atr",dirs_exist_ok=True)
            check_frozen(tree/"stage2_atr")
        cfg["frozen"]=args.frozen
        (run/"配置.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
        manifest={str(f.relative_to(tree)):sha(f) for f in tree.rglob("*.py")}
        (run/"代码哈希.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        env=env_for(run)
        subprocess.run([sys.executable,"-B","-c","import torch,torchvision,numpy,scipy,sklearn,cv2,PIL,matplotlib,timm; print(f'torch={torch.__version__} cuda={torch.cuda.is_available()}')"],env=env,cwd=str(run),check=True)
        print("准备完成；尚未训练或读取目标图像。",run)
        return
    guard(run,args)
    cfg=json.loads((run/"配置.json").read_text(encoding="utf-8"))
    tree=run/"代码";stage=tree/"stage2_atr"
    for k,h in json.loads((run/"代码哈希.json").read_text()).items():
        assert sha(tree/k)==h,k
    if args.action=="train":
        if cfg["frozen"]:raise RuntimeError("归档权重复测目录不训练")
        # 先训练 M1，再训练局部网络，再在源域锁定融合及去偏。
        start=stage/S2E
        cmd=f'''import sys
sys.path[:0]=[{str(start)!r},{str(stage)!r}]
import stage2e_cloudhead_v2 as m
import numpy as np
import torch
ms=m.d.base.build_master_split(np.random.default_rng(m.SEED))
cl=sorted(set(r["cls"] for r in ms["mat_records"]))
tif=m.s2c.preload_native_source_tifs(ms,{{c:i for i,c in enumerate(cl)}})
tr=m.build_shared_v2_train_val(tif["train"],"train",1200,seed_off=101000)
va=m.build_shared_v2_train_val(tif["val"],"val",240,seed_off=102000)
m.train_m1_mlp_bank(tr,va,m.OUT_DIR/"M1_MLP_v2",torch.device("cuda"))
assert m.d.base.AUDIT.target_reads==0
'''
        launch(run,content=cmd,name="01_风险训练")
        launch(run,path=stage/S5/"stage5_full_3stage_hmt.py",name="02_局部训练")
        launch(run,path=stage/S7/"stage7a_source_attribution_and_freeze.py",name="03_闭环训练")
        parent=check_frozen(stage)
        launch(run,path=stage/S7/"stage7a_amendment_and_falsification.py",extra={"CLSIPC_PARENT_SHA":parent},name="04_源域锁定")
        check_frozen(stage)
        print("源域训练、冻结完成；待批准评估。")
    else:
        check_frozen(stage)
        if not (stage/S7/"stage7_pre_target_amendment_manifest.json").is_file():raise RuntimeError("缺少冻结补充清单")
        launch(run,path=stage/S7/"stage7b_oneshot_frozen_target_eval.py",name="05_评估")
        print(stage/S7/"stage7b_oneshot_target_report.json")

if __name__=="__main__":main()
