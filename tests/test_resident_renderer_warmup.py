from types import SimpleNamespace as NS
import pytest
from pc.sim_runtime import warm_renderer


def test_lazy_native_warmup_discards_image_without_creating_any_source_or_writer():
    calls=[];clock=iter([100,750_000_100]);image=object()
    camera=NS(next_frame=lambda:(calls.append('render') or True,image))
    assert warm_renderer(camera,clock=lambda:next(clock))==dict(unpublished_frames=1,render_ns=750_000_000)
    assert calls==['render']
    assert set(vars(camera))=={'next_frame'}


@pytest.mark.parametrize('result',[(False,object()),(True,None)])
def test_failed_warmup_cannot_be_reported_ready(result):
    with pytest.raises(RuntimeError,match='warmup failed'):
        warm_renderer(NS(next_frame=lambda:result))
