"""Orderly whole-graph shutdown, including startup-locked input bins."""


def stop_pipeline(pipeline, gst, branches=None, *, timeout_s=5):
    if branches is not None:
        branches.prepare_shutdown()
    if pipeline.set_state(gst.State.NULL) == gst.StateChangeReturn.FAILURE:
        raise RuntimeError("shared pipeline NULL transition failed")
    result, state, _pending = pipeline.get_state(int(timeout_s * gst.SECOND))
    if result == gst.StateChangeReturn.FAILURE or state != gst.State.NULL:
        raise RuntimeError("shared pipeline did not reach NULL before cleanup")
    if branches is not None:
        branches.close()
