# 在服务器复验

代码和数据入口

- RA-SAR-CL-SIPC：`/myfile/projects/RA-SAR-CL-SIPC`，提交 `5dcf21af61412960af7e6535302022e3d70106f9`。
- 车辆输入：`/myfile/dataset/ATRNet-STAR/Ground_Range/Amplitude_8bit/amplitude/EOC_scene/train`。P2 划分、校验资产和旧权重谱系在 `audit.json`。
- 飞机输入：`/myfile/dataset/aircraft1point0/data`。原 Protocol B 在 `/myfile/experiment/CL_SIPC_AIRSHIP_20261129/manifests/protocol_aircraft.json`。历史几何和四通道实现的出处在 `aircraft_reused_functions.json`。
- Python：`/myfile/envs/clsipc_air_ship_20261129/bin/python`。版本见 `environment.json`，脚本默认使用物理 GPU 0。
- `scripts/IGARSS_Server_Protocol_ZH.md` 和 `scripts/paired_factorial.py` 是输入文件的精确副本。车辆冻结清单为 `freeze.json`。两套飞机冻结清单为 `air_freeze_150.json` 和 `air_freeze_188.json`。

## 从头训练与评估

每次创建一个新目录。下列命令会训练并评估三个车辆模型和六个飞机模型。

```bash
original=/myfile/projects/IGARSS_FACTORIAL_2027/run_20261228_111228_QFey
new_run=$(mktemp -d /myfile/projects/IGARSS_FACTORIAL_2027/repeat_XXXXXXXX)
mkdir "$new_run/scripts"
cp "$original"/scripts/*.py "$original"/scripts/*.md "$new_run/scripts/"
cp "$original"/{reproduce.sh,protocol_locked.json,aircraft_protocol_locked.json,environment.json} "$new_run/"
rm "$new_run/scripts/wall.py"
"$new_run/reproduce.sh" vehicle
"$new_run/reproduce.sh" aircraft
```

`wall_setup.py` 在新目录从原始文件重新隔离已验证的斜墙函数。生成的 `wall.py` 可与原运行的版本比对。训练的随机种子固定。不同驱动、CUDA 或 GPU 内核可能产生数值差异。记录使用的实际软件和设备，并在重跑前更新新目录的 `environment.json`。

## 从保存的 logits 复算指标

创建新的 CSV 输出路径。运行以下命令仅需 NumPy 和原始 NPZ。

```bash
original=/myfile/projects/IGARSS_FACTORIAL_2027/run_20261228_111228_QFey
py=/myfile/envs/clsipc_air_ship_20261129/bin/python
out=$(mktemp -d /myfile/projects/IGARSS_FACTORIAL_2027/reanalysis_XXXXXXXX)
for arm in main box_union smooth; do
  "$py" -B "$original/scripts/paired_factorial.py" "$original/scores_${arm}.npz" \
    --out "$out/vehicle_${arm}.csv" --bootstrap 10000 --seed 20270111
done
for scale in 150 188; do
  "$py" -B "$original/scripts/paired_factorial.py" "$original/aircraft_scores_${scale}.npz" \
    --out "$out/aircraft_${scale}.csv" --bootstrap 10000 --seed 20270111
done
OPENBLAS_NUM_THREADS=2 "$py" -B "$original/scripts/verify_outputs.py" vehicles
OPENBLAS_NUM_THREADS=2 "$py" -B "$original/scripts/verify_outputs.py" aircraft
```

车辆 logits 轴顺序为训练种子、扰动抽取、样本、ABCDEF 视图、类别。三个掩码文件的形状均为 `[3,3,3264,6,40]`。飞机文件每尺度为 `[3,3,1300,6,7]`，A/C/E 随供体抽取变化。车辆文件中 A/C/E 跨抽取完全相等。类别索引见车辆 `split.csv` 和飞机 `aircraft_test_index.npz`。

## 从已有结果生成补充材料

在已有逐样本 NPZ 的目录执行。逐类别输出需要文件名尚未存在，可在具备输入文件和脚本的独立复算目录运行。

```bash
cd /myfile/projects/IGARSS_FACTORIAL_2027/run_20261228_111228_QFey
py=/myfile/envs/clsipc_air_ship_20261129/bin/python
"$py" -B scripts/paper_fig1.py
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=tmp paper_tables.tex
```

逐类别飞机结果由 `scripts/aircraft_by_class.py` 从两个尺度的 NPZ 生成，保留全部接收场景的抽样框架。两个补充脚本仅使用已保存的结果。
