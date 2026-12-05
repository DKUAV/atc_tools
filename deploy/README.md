# Single-Container Offline Deployment on Ascend

[English](README.md) | [中文](README_zh.md)

This guide covers packing a tested Linux ARM64 application image for air-gapped Ascend lab hosts, fresh installation, 910B2 profiling acceptance, and offline upgrades/releases.

## 1. Prepare the Offline Bundle (Connected Host)

Pull the tested Linux ARM64 application image on an internet-connected machine and run the packing script:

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

The script writes `compose.yaml`, `lab.env.example`, `README.md`, `README_zh.md`, `images.txt`, `images.tar`, and `SHA256SUMS` into `atc-bundle/`. Transfer the entire `atc-bundle/` directory and the corresponding release receipt to the offline host.

## 2. Fresh Installation (Offline Host)

The commands below assume you are inside the transferred `atc-bundle/` directory. If running from the repository root instead, add `-f deploy/compose.yaml` to `docker compose` commands.

### 2.1 Verify and Load the Image

```bash
sha256sum -c SHA256SUMS
docker image load -i images.tar
```

Verify that the loaded image ID and platform (`linux/arm64`) match `images.txt`.

### 2.2 Configure Environment Variables and Permissions

Copy the template and edit `lab.env`:

```bash
cp lab.env.example lab.env
```

All environment variables supported by `compose.yaml` are listed below (items marked **Required** must be set in `lab.env`):

| Variable | Default | Description |
| --- | --- | --- |
| `ATC_APP_IMAGE` | **Required** | Exact image tag recorded in `images.txt`. |
| `SSH_CONFIG_DIR` | **Required** | Mounted at `/root/.ssh:ro`. Must be a root-owned directory (`0700`) containing a nonempty root-owned `authorized_keys` (`0600`). |
| `ATC_HOST_DATA_DIR` | `/srv/atc-tools` | Mounted at `/data`; must reside on a local Linux filesystem. Stores SQLite, model assets, and logs. **Stop the service before backing up this directory.** |
| `ATC_API_BIND` | `127.0.0.1` | Host bind address for HTTP API / Web Workbench; adjust for lab network access. |
| `ATC_API_PORT` | `8766` | Host port mapped to container port `8080`. |
| `ATC_SSH_BIND` | `127.0.0.1` | Host bind address for SSH; adjust for lab network access. |
| `ATC_SSH_PORT` | `2222` | Host port mapped to container port `22`. |
| `ATC_BROWSER_SECURE_COOKIES` | `1` | Enable HTTPS-only session cookies. Keep `1` behind an HTTPS reverse proxy; set `0` only for local loopback HTTP testing. |
| `ATC_BROWSER_SESSION_SECONDS` | `43200` | Browser session lifetime in seconds (default 12 hours). |
| `ATC_RUNTIME` | `ascend` | Container runtime. Set to `runc` on hosts without Ascend Docker Runtime for compilation or simulation. |
| `ASCEND_VISIBLE_DEVICES` | *(empty)* | Comma-separated physical 910B2 IDs, such as `5,3`. Each distinct ID provides one device slot. Leave empty for compilation without NPU execution. |
| `ATC_AMCT_TARGETS` | *(empty)* | Comma-separated list of validated INT8 targets (e.g. `310B4,910B2` in `lab.env.example`). |
| `ATC_SIMULATE_COMPILE` | `0` | Set `1` to enable hardware-free simulation mode; keep `0` in production. |
| `ATC_RUN_AS_ROOT` | `0` | Set to `1` to diagnose permissions by running Web Workbench and API tasks with container UID/GID `0`. Task executors share the root identity in this mode. |
| `ATC_CPUS` | `4` | Container CPU core limit (`cpus`). |
| `ATC_MEMORY_BYTES` | `8589934592` | Container memory limit in bytes (default 8 GiB, `mem_limit`). |
| `ATC_CPU_SLOTS` | `2` | Concurrent slots for CPU jobs (e.g. ONNX inspection, CPU inference). |
| `ATC_COMPILE_SLOTS` | `1` | Concurrent slots for compilation/quantization jobs. |
| `ATC_MAX_CALIBRATION_SAMPLES` | `16` | Positive limit for samples used by each service-managed AMCT calibration. The Debug Workbench uses the submitted sample order, and the Submission Workbench uses ascending numeric sample IDs. The limit applies only to calibration. |
| `ATC_TIMEOUT_SECONDS` | `900` | Per-job execution timeout in seconds (default 15 minutes). |
| `ATC_MAX_PENDING_JOBS` | `8` | Maximum queued pending jobs. |
| `ATC_MAX_UPLOAD_BYTES` | `536870912` | Max single upload size in bytes (default 512 MiB). |
| `ATC_MAX_LOG_BYTES` | `4194304` | Max log size per job in bytes (default 4 MiB). |
| `ATC_MAX_OUTPUT_BYTES` | `1073741824` | Max artifact output size per job in bytes (default 1 GiB). |
| `ATC_MAX_ACCOUNT_BYTES` | `4294967296` | Total storage quota per account in bytes (default 4 GiB). |
| `ATC_SCRATCH_BYTES` | `4294967296` | Scratch workspace size limit in bytes (default 4 GiB). |

### 2.3 Start the Service and Provision Credentials

```bash
# Start container and wait for /readyz healthcheck
docker compose --env-file lab.env up -d --no-build --pull never --wait

# Set password for a Web Workbench account
docker compose --env-file lab.env exec app atc_service set-browser-password lab-user

# Issue an API Bearer Token if needed (not required for Web Workbench only)
docker compose --env-file lab.env exec -T app atc_service issue-token lab-user
```

### 2.4 Access the workbench from another machine

Keep `ATC_API_BIND=127.0.0.1` for a reverse proxy on the service host. Terminate HTTPS at the proxy with a certificate trusted by the client, and forward the workbench site to `http://127.0.0.1:8766` (or the configured `ATC_API_PORT`). Keep `ATC_BROWSER_SECURE_COOKIES=1` and open the HTTPS URL in the browser.

With the default cookie settings, opening `http://<server-ip>:8766` can show the login page and accept the password, but the browser may reject the Secure session cookie. A local address reached through SSH port forwarding can behave differently because browsers treat loopback as a trusted origin.

## 3. Profiling Acceptance

The default deployment can compile a 910B2 OM without a device. To enable accuracy comparison and profiling, run `npu-smi info` on the host to identify the assigned 910B2, confirm the `ascend` Docker runtime is registered, and set these values in `lab.env`:

```dotenv
ATC_SIMULATE_COMPILE=0
ATC_RUNTIME=ascend
ASCEND_VISIBLE_DEVICES=0
```

Replace `0` with the assigned physical device IDs. With `5,3`, two tasks can run concurrently, one per card. The next task uses whichever card becomes free. A submission workbench job holds its card for its entire workflow, including its ATC stages. With `ATC_COMPILE_SLOTS=1`, one ordinary compilation or quantization job can also run alongside those two tasks. Inference logs report the physical ID and its CANN device ID. Apply the configuration after active jobs finish.

```bash
docker compose --env-file lab.env up -d --no-build --pull never --wait
curl -sS "http://127.0.0.1:8766/readyz"
```

Use the configured API port in the health check. Expect `checks.device` and `checks.msprof` to be `true`. Missing keys indicate a device was not configured or the worker has not reported yet. A `false` value means the worker could not see a device node or find `msprof`, respectively. After refreshing the workbench, select **910B2** and enable **Accuracy comparison** or **msprof profiling**. Upload the validation dataset and confirm the requested stage produces `accuracy.json` or `profiling.zip`.

Before running 910B2 profiling (`msprof`), observe the following isolation rules:

- Reserve exclusive access to the assigned 910B2 for the capture window, excluding SSH users and workloads in other containers.
- The scheduler limits each card to one service task at a time. Coordinate external workloads with the lab operator.
- If any external overlap occurs during capture, label the run as shared load and repeat the baseline on an idle device.
- For end-to-end comparisons, avoid heavy host compilation and keep the model, inputs, warm-up count, and measurement count fixed.

Recommended acceptance checks:

1. Run floating-point and INT8 conversions for both `310B4` and `910B2`.
2. Run accuracy comparison and profiling on `910B2`; submit an inference job while profiling is active and verify their device execution intervals do not overlap.
3. Cancel an in-progress profiling job and confirm all child processes exit before the next device job starts.

## 4. Offline Upgrades, Wheel Verification, and Releases

### 4.1 Image Upgrades

Each application build follows the `ascend-atc` base image channel in `deploy/base-image.txt`. CI resolves the channel once and records the exact base image in the container's `ATC_BASE_IMAGE` environment variable and the release receipt's `base-image` file.

To upgrade offline, import the newly tested image and use the deployment files from its bundle. Update `ATC_APP_IMAGE` in `lab.env` and enter the assigned physical ID in `ASCEND_VISIBLE_DEVICES` if the deployment uses a 910B2. Recreate the container with the existing data directory and SSH mounts.

> **Upgrading from legacy standalone `atc-service`**: The first upgrade must deploy the new image so the container entrypoint switches to the `atc_service` command. Subsequent wheel patch verifications can use the hot-install procedure below.

### 4.2 Candidate Wheel Verification (via SSH)

To test a candidate wheel without replacing the full image:

1. Drain active jobs.
2. Verify the candidate wheel's SHA-256 checksum.
3. Install over SSH inside the container:
   ```bash
   /opt/onnx/bin/python -I -m pip install --no-index --no-deps --force-reinstall ./PACKAGE.whl
   ```
4. New execution subprocesses load the updated tools automatically; restart the container if resident service code changed.
5. Record the original reproducer, verification result, and wheel checksum.

### 4.3 Production Releases

- **Release operators**:
  1. Select the validated candidate run in **ARM64 service CI** and verify its source commit and wheel checksum.
  2. Create the release tag on that exact commit.
  3. Dispatch the release workflow on that tag with the numeric candidate run ID in `wheel_run`. CI reuses that wheel to build and test the release image and attaches the receipt to the GitHub Release. (Ordinary development builds only publish a unique candidate tag and a `release-receipt` artifact.)
- **Offline production rollout**:
  1. Import the final tested application image, update `ATC_APP_IMAGE` in `lab.env`, and recreate the container with the same data and SSH mounts.
  2. Verify `/readyz`, the original reproducer, and downloading a historical artifact.
  3. Archive the source commit, wheel checksum, base image digest, and final registry digest.

## 5. Submission workbench

### Local preview

Build the WebUI from the repository root with Node.js 22.12+ or 24+. The same commands work in PowerShell, Linux, and WSL. The build writes static files under `src/atc_service/web/dist`. A Windows build can be served directly from the same checkout in WSL.

```text
npm --prefix frontend ci
npm --prefix frontend run build
```

On Linux or WSL 2, start the preview from the repository with a Python environment that has `atc_tools[service]` installed and a prepared sandbox filesystem. The launcher uses a fresh local database and displays the temporary `demo` account password. Open the printed loopback URL and press Ctrl+C in the launch terminal to stop the preview. Use `--port` if the default port 18766 is occupied.

```bash
sudo bash scripts/run_submission_preview.sh \
  --python "$PWD/.venv/bin/python" \
  --rootfs /srv/atc-submission/rootfs
```

### Deployment

Build the WebUI before running `uv build --wheel` for a service release. CI includes the static files in the wheel so the deployed FastAPI service can serve them offline.

Build the submission image from the tested application wheel and a pinned, initialized `vision_process_compiler` checkout. Use the same target platform as the application image.

```bash
docker buildx build --load --platform linux/arm64 \
  -f deploy/Dockerfile.submission \
  --build-arg ATC_APP_IMAGE=atc-tools-service:tested \
  --build-arg AIP_REVISION="$(git -C ../vision_process_compiler rev-parse HEAD)" \
  --build-context aip=../vision_process_compiler \
  -t atc-tools-submission:tested - < deploy/Dockerfile.submission
```

Use the same pinned AIP checkout to export the student SDK for Linux x86-64. The `aip-sdk` target exports an archive of the shared libraries, headers and notices. The submission image installs the corresponding target-architecture SDK under `/opt/aip` in the sandbox. Its digest is captured alongside the AIP revision in each submission. The application wheel provides the runner and callback headers.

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

Provide a clean AIP source tree with its submodules initialized, a matching Linux x86-64 ONNX Runtime CPU SDK, and the YOLO26n ONNX used by the demo. Verify the input archives and model against the release's recorded checksums. Test the extracted archive with the [Chinese demo instructions](../examples/cpp_processing/README.md).

Set `ATC_SUBMISSION_IMAGE`, `ATC_SUBMISSION_POLICY_FILE`, and `ATC_SUBMISSION_ARCHIVE_DIR` in `lab.env`. The policy file is an operator-authored JSON object with a `threshold` between zero and one for each accepted task type. Detection and instance segmentation accept a `match_iou` value greater than zero and at most one. The default matching threshold is 0.5. For example, `{"classification":{"threshold":0.98}}` enables classification with a 98% FP16 agreement requirement. Revisions retain the policy in effect when they were queued. Recreate the container after replacing the mounted policy file.

The archive directory must exist and be writable by the application service account (UID 10001). The WebUI provides account-scoped links, and `ATC_SUBMISSION_COLLECTORS` adds read access to archived deliveries for a comma-separated list of existing accounts. To share the directory through Samba, grant authorized clients read-only access through the service UID or equivalent filesystem ACLs.

Run the submission service on a Linux host or Linux VM with unprivileged user namespaces, Bubblewrap, and libseccomp. Use the application's Python environment and the same vendor Python and CANN toolchain as the service image. Export `/opt/atc-submission-rootfs` from the built image to a root-owned directory on that host. Set `ATC_SUBMISSION_ROOTFS` to that directory, `ATC_SUBMISSION_POLICY` to the policy JSON, `ATC_SUBMISSION_ARCHIVE` to the archive directory, and `ATC_SUBMISSION_AIP_REVISION` to the recorded build revision. Start the installed service with `atc_service serve` as the deployment operator. The launcher provisions the service and executor UIDs and keeps the API, scheduler, and algorithm execution under their designated accounts.

`compose.submission.yaml` is available for a site runtime that supports Bubblewrap's full nested isolation. Docker Desktop's default profile failed the namespace setup probe during local testing. A second probe reached the namespace setup but could not write the per-namespace limit through Docker's read-only `/proc/sys`. Use native Linux or the site's approved compatible runtime. The scheduler reports `submission_sandbox` in `/readyz` after probing as the nonroot executor. Check the scheduler log if the probe fails.

With `ATC_SIMULATE_COMPILE=1`, ONNX and the C++ callbacks run normally. Simulated acceptance is shown in the Web UI and has no production archive. For production, provision the 910B2 device and install CANN operator kernels for both the 910B and 310B families. Configuration tables for a SoC can be present even when its compiled kernels are missing. Test one submission and verify four OM files, the FP16 golden decision, and both 910B2 profiles before opening the workbench to submitters.

For the CANN 8.5 image, inspect `$ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe/kernel/config`. It should contain both `ascend910b` and `ascend310b` before attempting the corresponding builds.

An authenticated CPU smoke is available in `tests/service/submission_smoke.py`. Point `ATC_SMOKE_URL` at the simulated service and supply the provisioned browser accounts through `ATC_SMOKE_USER_A`, `ATC_SMOKE_PASSWORD_A`, `ATC_SMOKE_USER_B`, and `ATC_SMOKE_PASSWORD_B`.
