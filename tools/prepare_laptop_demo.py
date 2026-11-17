"""Render a review bundle for the intended laptop demo host; never install or contact hosts."""
import argparse
import json
from pathlib import Path
from common.pc_host import seal
from tools.deployment import render_unit


def prepare(root, output, release_name="tonight-20261117-laptop"):
    root, output = Path(root), Path(output)
    if not release_name or Path(release_name).name != release_name or release_name in (".", ".."):
        raise ValueError("one release directory name required")
    output.mkdir(parents=True, exist_ok=False)
    home = Path("/home/tankman")
    project = home / "Desktop/project"
    source = project / "IDCS-releases" / release_name
    va = project / "deployments/two-pc-hosts-20261117/va-upstream"
    context = dict(home=str(home), python=str(project/"bin/python3"), host="laptop",
        gl_render_node="/dev/dri/renderD128", gl_render_pci_address="0000:03:00.0", va_encoder_factory="vah264enc",
        gst_plugin_path=str(va/"build6/sys/va"), gst_registry=str(va/"registry-1.24.4.bin"))
    selection = dict(version=1, active_pc_host="laptop", operation=release_name+"-sealed")
    selection["sha256"] = seal(selection)
    # render_unit reads context beside its source. Use a private temporary source
    # layout and substitute only the reviewed release root in the rendered text.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)/"IDCS-releases"/release_name
        (scratch/"deploy").mkdir(parents=True)
        (scratch/"deploy/host-context.json").write_text(json.dumps(context))
        units = output/"units"; units.mkdir()
        for template in sorted((root/"deploy/resident-systemd/pc").iterdir()):
            if template.suffix in (".service", ".target"):
                text = render_unit(template.read_text(), scratch).replace(str(scratch), str(source))
                # @PROJECT@ must resolve to the laptop, not the rendering machine.
                text = text.replace(str(scratch.parent.parent), str(project))
                (units/template.name).write_text(text)
    for name, value in [("host-context.json",context),("active-pc-host.json",selection)]:
        (output/name).write_text(json.dumps(value,indent=2)+"\n")
    (output/"scope.json").write_text(json.dumps(dict(intended_demo_host="laptop", release_path=str(source),
        baseline_commit="8b6332c591afa6942c6bdfdd0f924700752f105c", apply_ready=False,
        reason="Fresh four-host capture, external asset seals, laptop sudo coordination and qualification required; rendered files are review inputs only.",
        service_actions=False),indent=2)+"\n")
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--release-name",default="tonight-20261117-laptop")
    a=p.parse_args()
    print(prepare(Path(__file__).resolve().parents[1],a.output,a.release_name))

if __name__=="__main__":main()
