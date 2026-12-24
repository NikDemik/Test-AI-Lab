"""Explicit application files shared by the Windows and Linux packages."""
import shutil
import uuid


def publish(archive, output):
    # A rename from a private temporary directory preserves its restricted ACL on
    # NTFS. Create the final file under dist so it inherits the normal access list.
    stage = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(archive, stage)
        stage.replace(output)
    finally:
        stage.unlink(missing_ok=True)


FILES = ("platform_tools.py", "ui.py", "launcher.py", "download_dialog.py", "downloads.py", "lab.py", "compatibility.py",
         "decode_benchmark.py", "decode_ui.py",
         "manual_args.py", "manual-parameters-0.8.0.txt", "manual-parameters-0.10.0.txt",
         "manual-parameters-0.11.0.txt",
         "placement.py", "reports.py", "prompts.py", "benchmark_log.py",
         "basalt_host.py", "engine_env.py", "engine_manager.py", "engine_dialog.py", "benchmark_results.py",
         "test-ai-lab.ico", "README.md", "LICENSE")
