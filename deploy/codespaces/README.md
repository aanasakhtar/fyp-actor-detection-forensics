# Public CPU copy in GitHub Codespaces, with GPU hand-off

A codespace runs the prototype server on CPU and makes it reachable at a public HTTPS link. No
cloud account or card is needed: it uses the GitHub account that creates the codespace. When a
GPU machine runs `prototype/scripts/gpu_worker.py`, new analyses go to it instead (with Skyra-RL);
otherwise the codespace analyses on its own CPU and shows Skyra-RL as unavailable.

## Create it

1. Open
   <https://codespaces.new/aanasakhtar/fyp-actor-detection-forensics/tree/feat/cloud-cpu-host?devcontainer_path=.devcontainer%2Flikeness-prototype%2Fdevcontainer.json>
   (after merging, use `main` instead of the branch), choose the **2-core / 8 GB** machine, and click
   **Create codespace**. The first build takes about 10 to 15 minutes: it installs CPU PyTorch and
   downloads SCRFD, ArcFace and GenD PE-L (about 2 GB) into the image.
2. When it is ready, the terminal prints:

   ```
   Public link:      https://<codespace-name>-8080.app.github.dev
   Access password:  ...
   GPU worker token: ...
   ```

   Run `cat prototype/data/ACCESS.txt` to see it again. To choose your own password or token, add
   `FYP_ACCESS_PASSWORD` (12+ characters) and `FYP_WORKER_TOKEN` (24+ characters) as Codespaces
   secrets for this repository at <https://github.com/settings/codespaces>, then restart the codespace.
3. If the link says the port is private, open the **Ports** tab, right-click port 8080 and choose
   **Port Visibility > Public**. (`start.sh` tries to do this with `gh codespace ports visibility`.)
4. Optional, for Stage-1 P3_Temporal_PE: drag `p3_temporal_pe.pt` into the `weights/` folder in the
   file explorer (it is not in git), then run `bash deploy/codespaces/start.sh` to restart the server.
   Until then the Models page shows P3 as unavailable and GenD PE-L gives the manipulation score.

The GitHub Pages copy can also use it: open the Pages site, enter the codespace link in the banner and
click **Connect** (the codespace allows `https://aanasakhtar.github.io`).

## What to know

* **It only runs while the codespace is running.** A codespace stops after its idle timeout, which
  counts your activity in the editor or terminal, not visits to the link. Set the timeout to the
  maximum (240 minutes) at <https://github.com/settings/codespaces>, and start the codespace from
  <https://github.com/codespaces> before a demo. On start, the server comes back by itself.
* **Free usage:** GitHub Free accounts get 120 core-hours of compute and 15 GB-months of storage a
  month ([GitHub docs](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces)),
  so about 60 hours a month on the 2-core machine. With no payment method on file, the codespace is
  blocked once that runs out; it never bills you.
* **Data:** actors, reference photos, uploads and cases are kept in `prototype/data/` inside the
  codespace (gitignored). They survive stops and rebuilds, and are deleted with the codespace.
* **Security:** every page with data needs the access password. The worker token only lets a GPU
  worker take jobs and post results.

## Connect a GPU machine

On the GPU machine (the repository checked out at this branch, with the GPU environment from
`gpu-setup/windows-gpu-run.ps1` or a Linux equivalent), stop any local prototype server, then:

```bash
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_DISABLE_XET=1 USE_HUB_KERNELS=NO
export FYP_ENABLE_SKYRA=1 FYP_SKYRA_4BIT=1 FYP_SKYRA_MAX_TOKENS=1024
export FYP_WORKER_SERVER=https://<codespace-name>-8080.app.github.dev
export FYP_WORKER_TOKEN=<GPU worker token>
python prototype/scripts/gpu_worker.py
```

It only makes outgoing HTTPS requests. While it runs, the Models page shows **GPU worker: online**
and new cases say **Analysed on: GPU worker '<name>'**. Details of the hand-off are in
`deploy/cloud-cpu/README.md` ("Connect the GPU PC").
