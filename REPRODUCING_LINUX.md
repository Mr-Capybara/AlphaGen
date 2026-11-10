# AlphaGen Linux 运行说明

## 重建环境

从本仓库根目录在 Bash 中运行。Ubuntu 22.04 x86_64 使用 Python 3.8.20，由 uv 0.13.7 安装。Gym 0.21.0 需要用固定的旧版工具构建，下载后先校验源码包。

```bash
mkdir -p .uv-cache
python3 -m pip install --target .uv-cache/bootstrap uv==0.13.7
uv_bin="$PWD/.uv-cache/bootstrap/bin/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.python" UV_CACHE_DIR="$PWD/.uv-cache/packages"
"$uv_bin" python install 3.8.20 --no-bin
"$uv_bin" venv --python 3.8.20 .venv
"$uv_bin" pip install --python .venv/bin/python pip==23.0.1 setuptools==65.5.0 wheel==0.38.4

gym="$PWD/.uv-cache/gym-0.21.0.tar.gz"
curl -fsSL 'https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz' -o "$gym"
printf '%s  %s\n' 0fd1ce165c754b4017e37a617b097c032b8c3feb8a0394ccc8777c7c50dddff3 "$gym" | sha256sum -c -
.venv/bin/python -m pip install --no-deps --no-build-isolation "$gym"
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-linux.lock.txt
.venv/bin/python -m pip check
```

Linux 锁保留原核心版本，移除 Windows 专用的 `win32_setctime`，并将 Linux 安装源无法取得的 `simplejson==4.2.0` 改为 `4.1.2`。PyQLib 的 Linux 依赖也一并锁定。

## 数据与短跑

使用从 Windows 迁入的 `data/tushare-csi300`，无需下载数据。正式配置中的快照清单哈希继续生效。需要检查 Tushare 时，先在实际作业进程加载服务器用户的凭据文件，再调用项目原有探针。

```bash
. "$HOME/.config/tushare/env.sh"
.venv/bin/python -m data_collection.fetch_tushare_data --probe
```

```bash
export ALPHAGEN_QLIB_DIR="$PWD/data/tushare-csi300"
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/out/mpl" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for run in linux-smoke linux-smoke-repeat; do
  .venv/bin/python train_maskable_ppo.py --seed 0 --pool-capacity 10 --steps 2048 --device cpu --output-dir "out/$run"
done
```

检查两个运行目录下 `checkpoints/*/2048_steps_pool.json` 和 `2048_steps_valid.json`。正式训练与测试仍使用 [KDD 复现说明](REPRODUCING_KDD.md) 的冻结配置，从 Bash 调用 `.venv/bin/python reproduce_table2.py`。

Windows 的 `out/`、`data/synthetic_qlib/` 和 `data/tushare-csi300.work/raw/` 未随快照迁入。若从原机补拷，历史输出建议单独保存，避免覆盖 Linux 结果。原始缓存须保留原文件名，并与 `data/tushare-csi300/snapshot.json` 的 `raw_sha256` 对应，供 AlphaForge 的派生脚本核验。

训练和验证分别保留 2,411 与 224 个特征日，末条标签分别在 2018-12-28 和 2019-12-31 结束。正式测试入口沿用既有的 486 个特征日，最后一个特征日为 2021-12-31，其收益标签使用测试区间后、已包含在快照中的 2022-02-07 行情。统一评测前应明确是否采用这个测试边界。
