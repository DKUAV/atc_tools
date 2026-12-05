# 昇腾单容器离线部署指南

[English](README.md) | [中文](README_zh.md)

本文档用于将已测试的 Linux ARM64 应用镜像打包并部署到无外网环境的昇腾实验室主机，涵盖离线打包、首次安装、910B2 性能采集验收，以及离线升级与版本发布流程。

## 1. 准备离线包（联网环境）

在联网主机上拉取测试通过的 Linux ARM64 应用镜像，执行打包脚本：

```bash
# Linux / macOS (Bash)
export ATC_APP_IMAGE="<tested-arm64-image-tag>"
docker pull "$ATC_APP_IMAGE"
bash deploy/pack-offline.sh --output-dir atc-bundle --image "$ATC_APP_IMAGE"
```

```powershell
# Windows (PowerShell)
$env:ATC_APP_IMAGE = "<tested-arm64-image-tag>"
docker pull --platform linux/arm64 $env:ATC_APP_IMAGE
pwsh deploy/pack-offline.ps1 -OutputDir atc-bundle -Image $env:ATC_APP_IMAGE
```

打包脚本会将 `compose.yaml`、`lab.env.example`、`README.md`、`README_zh.md`、`images.txt`、`images.tar` 及校验文件 `SHA256SUMS` 输出到 `atc-bundle/` 目录。将整个 `atc-bundle/` 目录及对应的发布回执（release receipt）传输到离线主机。

## 2. 首次安装（离线主机）

以下命令默认在解压后的离线包目录（`atc-bundle/`）内执行；如在仓库根目录执行，请为 `docker compose` 命令加上 `-f deploy/compose.yaml`。

### 2.1 校验并导入镜像

```bash
sha256sum -c SHA256SUMS
docker image load -i images.tar
```

导入完成后，核对镜像 ID 和平台架构（`linux/arm64`）与 `images.txt` 中的记录一致。

### 2.2 配置环境变量与目录权限

复制环境模板并编辑 `lab.env`：

```bash
cp lab.env.example lab.env
```

`compose.yaml` 支持的全部环境变量如下（带 `必填` 标记的项必须在 `lab.env` 中显式配置）：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `ATC_APP_IMAGE` | **必填** | 填写 `images.txt` 中对应的精确镜像标签。 |
| `SSH_CONFIG_DIR` | **必填** | 挂载为容器 `/root/.ssh:ro`。需为 root 所有的目录（权限 `0700`），目录内包含非空、root 所有的 `authorized_keys`（权限 `0600`）。 |
| `ATC_HOST_DATA_DIR` | `/srv/atc-tools` | 挂载为容器 `/data`，需指向本地 Linux 文件系统上的专用目录。应用会在此初始化 SQLite 数据库并存放模型资产与日志。**备份该目录前必须先停止服务。** |
| `ATC_API_BIND` | `127.0.0.1` | HTTP API / Web 工作台宿主机绑定地址，实验室网络访问请按需调整。 |
| `ATC_API_PORT` | `8766` | HTTP API / Web 工作台宿主机端口（映射到容器 `8080`）。 |
| `ATC_SSH_BIND` | `127.0.0.1` | SSH 宿主机绑定地址，实验室网络访问请按需调整。 |
| `ATC_SSH_PORT` | `2222` | SSH 宿主机端口（映射到容器 `22`）。 |
| `ATC_BROWSER_SECURE_COOKIES` | `1` | 是否启用安全 Cookie。生产/内网请通过 HTTPS 反向代理访问并保持 `1`；仅本机回环 HTTP 测试时可设为 `0`。 |
| `ATC_BROWSER_SESSION_SECONDS` | `43200` | 浏览器登录会话有效期（秒），默认 12 小时。 |
| `ATC_RUNTIME` | `ascend` | 容器运行时。未安装 Ascend Docker Runtime 的主机可设为 `runc`，用于编译或模拟。 |
| `ASCEND_VISIBLE_DEVICES` | 空 | 填写以逗号分隔的 910B2 物理设备 ID，例如 `5,3`。每个 ID 对应一个设备槽位，ID 必须互不重复。只做转换时留空。 |
| `ATC_AMCT_TARGETS` | 空 | 已完成验证的 INT8 目标芯片列表，逗号分隔（`lab.env.example` 示例为 `310B4,910B2`）。 |
| `ATC_SIMULATE_COMPILE` | `0` | 设为 `1` 开启无昇腾硬件的模拟模式；真实部署保持 `0`。 |
| `ATC_RUN_AS_ROOT` | `0` | 排查权限问题时设为 `1`，网页工作台和 API 提交的任务会以容器内 UID/GID `0` 执行。此模式下任务执行进程共用 root 身份。 |
| `ATC_CPUS` | `4` | 容器可用 CPU 核数上限（`cpus`）。 |
| `ATC_MEMORY_BYTES` | `8589934592` | 容器内存上限（字节，默认 8 GiB，`mem_limit`）。 |
| `ATC_CPU_SLOTS` | `2` | CPU 类任务（如 ONNX 检查、CPU 推理）的并发槽位数。 |
| `ATC_COMPILE_SLOTS` | `1` | 编译/量化类任务的并发槽位数。 |
| `ATC_MAX_CALIBRATION_SAMPLES` | `16` | 服务每次 AMCT 量化使用的校准样本数上限，须为正整数。调试工作台按提交顺序取前 N 组，提交工作台按样本数字编号取前 N 组。验证集使用全部样本。 |
| `ATC_TIMEOUT_SECONDS` | `900` | 单个任务的执行超时时间（秒，默认 15 分钟）。 |
| `ATC_MAX_PENDING_JOBS` | `8` | 允许排队等待的最大任务数。 |
| `ATC_MAX_UPLOAD_BYTES` | `536870912` | 单个上传文件大小上限（字节，默认 512 MiB）。 |
| `ATC_MAX_LOG_BYTES` | `4194304` | 单个任务日志大小上限（字节，默认 4 MiB）。 |
| `ATC_MAX_OUTPUT_BYTES` | `1073741824` | 单个任务输出产物大小上限（字节，默认 1 GiB）。 |
| `ATC_MAX_ACCOUNT_BYTES` | `4294967296` | 单个账号的总存储配额上限（字节，默认 4 GiB）。 |
| `ATC_SCRATCH_BYTES` | `4294967296` | 任务临时工作区空间上限（字节，默认 4 GiB）。 |

### 2.3 启动服务并初始化账号

```bash
# 启动容器并等待 /readyz 健康检查通过
docker compose --env-file lab.env up -d --no-build --pull never --wait

# 为 Web 工作台设置账号密码
docker compose --env-file lab.env exec app atc_service set-browser-password lab-user

# 按需为 HTTP API 签发 Bearer Token（仅使用 Web 工作台时无需执行）
docker compose --env-file lab.env exec -T app atc_service issue-token lab-user
```

### 2.4 从远程机器访问工作台

如果反向代理与服务部署在同一台机器上，保持 `ATC_API_BIND=127.0.0.1`。在代理上配置客户端信任的 HTTPS 证书，并将工作台整个站点转发到 `http://127.0.0.1:8766`（端口以 `ATC_API_PORT` 为准）。保持 `ATC_BROWSER_SECURE_COOKIES=1`，从远程浏览器打开 HTTPS 地址。

在默认 Cookie 设置下，通过 `http://<服务器IP>:8766` 可以打开登录页，密码校验也可能通过，但浏览器可能拒收带 `Secure` 的会话 Cookie。通过 SSH 隧道访问时，浏览器打开的是本机回环地址，会按受信任来源处理。

## 3. 性能采集验收（Profiling）

默认部署可以离线编译 910B2 OM。要启用精度对比和性能采集，请先在宿主机运行 `npu-smi info` 确认分配的 910B2 设备，确认 Docker 已注册 `ascend` 容器运行时，再在 `lab.env` 中设置以下值：

```dotenv
ATC_SIMULATE_COMPILE=0
ATC_RUNTIME=ascend
ASCEND_VISIBLE_DEVICES=0
```

将 `0` 替换为实际分配的物理设备 ID。配置 `5,3` 时，两张卡可以各跑一个任务，哪张卡先空闲就领取下一个任务。提交工作台任务从开始到结束独占一张卡，包括其中的 ATC 编译阶段。如果同时设置 `ATC_COMPILE_SLOTS=1`，还可以并行执行一个普通编译或量化任务。推理日志会记录物理 ID 及其对应的 CANN 设备 ID。等待正在运行的任务完成后，应用配置并检查服务状态。

```bash
docker compose --env-file lab.env up -d --no-build --pull never --wait
curl -sS "http://127.0.0.1:8766/readyz"
```

健康检查的端口以 `ATC_API_PORT` 为准。预期 `checks.device` 和 `checks.msprof` 均为 `true`。如果字段缺失，检查设备配置和调度器是否已上报状态。如果字段为 `false`，分别检查容器设备节点和 `msprof` 是否可见。刷新工作台后选择 **910B2**，勾选 **精度对比** 或 **msprof 性能采集** 并上传验证集，确认所选阶段生成 `accuracy.json` 或 `profiling.zip`。

进行 910B2 性能采集（`msprof`）前，请确认以下环境隔离要求：

- 为目标 910B2 预留独占时间窗口，避免 SSH 用户或其他容器同时占用设备。
- 调度器保证每张卡同时只运行一个服务任务。容器外部任务需与实验室运维人员协调。
- 若采集期间存在外部重叠负载，应将结果标注为共享负载，并在设备空闲时重跑基线。
- 进行端到端性能对比时，避免宿主机重度编译干扰，并固定模型、输入样本、预热次数和测量次数。

建议的验收检查项：

1. 对 310B4 和 910B2 两个目标分别执行浮点与 INT8 转换。
2. 在 910B2 上运行精度对比与性能采集；在性能采集执行期间提交推理任务，确认两者的设备执行区间不重叠。
3. 取消一次正在执行的性能采集任务，确认其子进程已全部退出后，下一个设备任务才开始启动。

## 4. 离线升级、Wheel 验证与发布

### 4.1 镜像升级

每次应用镜像构建都会跟踪 `deploy/base-image.txt` 中的 `ascend-atc` 基础镜像通道。CI 会解析当前通道一次，并将实际使用的基础镜像记录在应用容器的 `ATC_BASE_IMAGE` 环境变量以及发布回执的 `base-image` 文件中。

离线升级时，导入新测试通过的镜像并使用该离线包中的部署文件。更新 `lab.env` 中的 `ATC_APP_IMAGE`。如果部署使用 910B2，把已分配的物理设备 ID 填入 `ASCEND_VISIBLE_DEVICES`。沿用原有的数据目录和 SSH 挂载重建容器。

> **从旧版独立 `atc-service` 迁移注意**：首次升级必须直接部署新镜像，确保容器启动入口切换到新的 `atc_service` 命令；完成此次切换后，后续的 wheel 补丁验证才可使用下文的热更新步骤。

### 4.2 候选 Wheel 离线验证（通过 SSH）

如需在不替换整包镜像的前提下快速验证候选 wheel：

1. 排空服务中正在运行的任务。
2. 校验候选 wheel 文件的 SHA-256 校验和。
3. 通过 SSH 登录容器执行覆盖安装：
   ```bash
   /opt/onnx/bin/python -I -m pip install --no-index --no-deps --force-reinstall ./PACKAGE.whl
   ```
4. 新启动的任务子进程会自动加载更新后的工具；如果常驻服务代码有变更，重启当前容器即可。
5. 记录原始复现用例、验证结果和 wheel 校验和。

### 4.3 正式发布与生产上线

- **发布操作员流程**：
  1. 在 **ARM64 service CI** 中选定已验证的候选运行记录，核对其源码 commit 与 wheel 校验和。
  2. 在该精确 commit 上创建发布标签（release tag）。
  3. 在该 tag 上手动触发发布工作流，将候选运行记录的数字 ID 填入 `wheel_run` 参数。CI 会复用该 wheel 构建并测试最终镜像，并将发布回执附加到 GitHub Release。（普通开发分支构建成功后仅发布唯一的候选 tag 和 `release-receipt` 制品。）
- **离线主机正式上线**：
  1. 导入最终测试通过的应用镜像，更新 `lab.env` 中的 `ATC_APP_IMAGE`，保持原有数据目录和 SSH 挂载不变重建容器。
  2. 验证服务就绪状态（`/readyz`）、原始复现用例以及历史产物的正常下载。
  3. 归档记录本次发布的源码 commit、wheel 校验和、基础镜像 digest 和最终镜像仓库 digest。

## 5. 提交工作台

### 本地预览

使用 Node.js 22.12+ 或 24+，从仓库根目录构建 WebUI。以下命令可以在 PowerShell、Linux 或 WSL 运行。构建产物保存在 `src/atc_service/web/dist`，通过 WSL 启动同一份仓库时，可以直接使用 Windows 生成的产物。

```text
npm --prefix frontend ci
npm --prefix frontend run build
```

在 Linux 或 WSL 2 中，从仓库目录启动预览。准备好安装了 `atc_tools[service]` 的 Python 环境和沙箱文件系统。脚本每次启动会创建独立的本地数据库，并打印临时 `demo` 账号密码。打开终端显示的本机地址，按 Ctrl+C 停止预览。如果默认端口 18766 已被占用，可用 `--port` 选择其他端口。

```bash
sudo bash scripts/run_submission_preview.sh \
  --python "$PWD/.venv/bin/python" \
  --rootfs /srv/atc-submission/rootfs
```

### 部署

打包服务版本时，先构建 WebUI，再执行 `uv build --wheel`。CI 会把前端静态文件放入 wheel，部署后由 FastAPI 离线提供。

用已验证的应用镜像和固定 commit 的 `vision_process_compiler` 构建提交镜像。构建前初始化算法库的子模块，构建平台与应用镜像保持一致。

```bash
docker buildx build --load --platform linux/arm64 \
  -f deploy/Dockerfile.submission \
  --build-arg ATC_APP_IMAGE=atc-tools-service:tested \
  --build-arg AIP_REVISION="$(git -C ../vision_process_compiler rev-parse HEAD)" \
  --build-context aip=../vision_process_compiler \
  -t atc-tools-submission:tested - < deploy/Dockerfile.submission
```

用同一个固定的 AIP checkout 导出 Linux x86-64 学生版 SDK。`aip-sdk` 目标导出动态库、头文件和许可证。提交镜像把目标架构的 SDK 安装到沙箱里的 `/opt/aip`，每次提交都会记录 AIP 修订和归档摘要。应用 wheel 提供 runner 和回调接口头文件。

```bash
docker buildx build --platform linux/amd64 --target aip-sdk \
  -f deploy/Dockerfile.submission \
  --build-arg AIP_REVISION="$(git -C ../vision_process_compiler rev-parse HEAD)" \
  --build-context aip=../vision_process_compiler \
  --output type=local,dest=dist/aip-sdk-amd64 .

bash scripts/package_submission_demo.sh \
  dist/aip-sdk-amd64/aip-sdk.tar.gz /path/to/onnxruntime-linux-x64.tar.gz \
  /path/to/yolo26n.onnx dist/atc-demo-linux-x86_64.tar.gz
```

准备干净且已初始化子模块的 AIP 源码、Linux x86-64 ONNX Runtime CPU SDK 和示例使用的 YOLO26n ONNX，对照发布记录校验这些输入的摘要。解压最终包，用 [demo 说明](../examples/cpp_processing/README.md) 验收。

在 `lab.env` 中配置 `ATC_SUBMISSION_IMAGE`、`ATC_SUBMISSION_POLICY_FILE` 和 `ATC_SUBMISSION_ARCHIVE_DIR`。收集方用 JSON 配置各任务的 FP16 一致性门槛。例如 `{"classification":{"threshold":0.98}}` 启用分类，要求 FP16 一致性达到 98%。检测和实例分割还可以配置 `match_iou`，默认 0.5。每个提交版本保留入队时的规则。替换已挂载的策略文件后重建容器。

归档目录需提前创建，并允许应用服务账号（UID 10001）写入。浏览器下载按账号授权，`ATC_SUBMISSION_COLLECTORS` 用逗号分隔具有归档读取权限的现有账号。Samba 可通过服务 UID 或对应的文件 ACL 向授权客户端提供只读访问。

在支持非 root 用户命名空间、Bubblewrap 和 libseccomp 的 Linux 宿主机或 Linux 虚拟机上运行提交服务。保留应用所用的 Python 环境及厂商 Python、CANN 工具链。从构建镜像导出 `/opt/atc-submission-rootfs` 到受管理员控制的本地目录。设置 `ATC_SUBMISSION_ROOTFS` 为该目录、`ATC_SUBMISSION_POLICY` 为策略文件、`ATC_SUBMISSION_ARCHIVE` 为归档目录，并用 `ATC_SUBMISSION_AIP_REVISION` 记录算法库构建版本。由部署账号执行 `atc_service serve`。启动脚本会准备服务和执行 UID。

`compose.submission.yaml` 适用于支持完整 Bubblewrap 嵌套隔离的现场容器运行时。本机 Docker Desktop 默认策略未通过命名空间探针，后续探针还遇到只读 `/proc/sys` 无法设置命名空间内的限制。可使用原生 Linux 或现场已审核的兼容运行时。启动后检查 `/readyz` 中的 `submission_sandbox`，失败原因见调度器日志。

本机可用 `ATC_SIMULATE_COMPILE=1` 验证。ONNX 和 C++ 回调真实运行，页面显示模拟验收状态，正式交付包只在真机验收后生成。生产环境需准备 910B2 设备及 910B、310B 两个系列的 CANN 算子 kernel。SoC 配置表存在时，仍需确认对应 kernel 已安装。上线前用 910B2 真机跑通一次提交，检查四个 OM、FP16 的 Golden 判定和两份 910B2 性能报告。

如果使用 CANN 8.5 镜像，可以检查 `$ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe/kernel/config` 是否同时包含 `ascend910b` 和 `ascend310b`。这一步可以提前发现缺少目标芯片算子包的问题。

模拟服务可运行 `tests/service/submission_smoke.py`。使用 `ATC_SMOKE_URL` 指向测试服务，并通过 `ATC_SMOKE_USER_A`、`ATC_SMOKE_PASSWORD_A`、`ATC_SMOKE_USER_B` 和 `ATC_SMOKE_PASSWORD_B` 提供已创建的两个测试账号。
