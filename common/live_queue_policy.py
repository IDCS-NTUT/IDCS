"""Permanent graph contract for every live video builder.

File replay is deliberately outside this policy. Encoded live buffering must
use the complete-AU resync element; a bounded non-leaky GstQueue is insufficient.
"""
import re


def assert_live_queue_policy(description):
    for match in re.finditer(r'(?<![\w])queue(?=\s|!)([^!)]*)', description):
        properties=match.group(1)
        prefix=description[:match.start()]
        formats=list(re.finditer(r'h264parse|rtph264pay|(?:nvh264|nvv4l2h264|openh264|x264|vah264)enc|(?:nvv4l2|v4l2h264|avdec_h264|nvh264)decoder|avdec_h264|nvh264dec|v4l2h264dec|video/x-raw',prefix))
        if formats:
            last=formats[-1].group(0)
            assert not (last in ('h264parse','rtph264pay') or last.endswith('enc')), 'encoded hop requires AU resync valve'

        assert 'leaky=downstream' in properties, f'blocking live queue: {match.group(0)}'
        assert re.search(r'max-size-buffers=1(?:\s|$)',properties), f'raw live queue depth: {match.group(0)}'
    for match in re.finditer(r'(?<![\w])appsrc(?=\s)([^!]*)',description):
        props=match.group(1)
        assert all(p in props for p in ('block=false','max-buffers=1','leaky-type=downstream'))
    for match in re.finditer(r'(?<![\w])appsink(?=\s)([^!]*)',description):
        props=match.group(1)
        assert 'drop=true' in props and 'max-buffers=1' in props
    # No raw FIFO directly on either hardware or software decoder's output.
    for match in re.finditer(r'(?:nvv4l2decoder|v4l2h264dec|avdec_h264|nvh264dec)\b[^!]*!([^!]+)',description):
        boundary=match.group(1)
        # A capsfilter is allowed before the Pi queue; no active work is.
        if boundary.strip().startswith('video/x-raw'):
            boundary=description[match.end():].lstrip(' !').split('!')[0]
        assert 'queue ' in boundary and 'leaky=downstream' in boundary and re.search(r'max-size-buffers=1(?:\s|$)',boundary), boundary
