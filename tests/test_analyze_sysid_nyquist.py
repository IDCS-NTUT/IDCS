import csv
import json
import math

import numpy as np
import pytest

from tools import analyze_sysid_nyquist as nyquist


SIGNALS = ('cmd_rate_rad_s', 'angle_rad')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_stepped_sine(path, axis='yaw'):
    rows = []
    expected = np.array([4, 1.4, 0.5]) * np.exp(1j * np.deg2rad([-40, -100, -202]))
    for setting, (f, g) in enumerate(zip((1, 2, 4), expected)):
        start = setting * 10
        for k in range(600 // f):
            t = k / 100 + 0.001 * math.sin(0.5 * k)
            tx_time = t + 0.006
            target = math.sin(2 * math.pi * f * tx_time)
            response = (g * np.exp(2j * np.pi * f * t)).imag + 3.0 - 0.03 * t
            if t < 1 / f:
                response += 10 * math.cos(2 * math.pi * f * t)
            offset = 1_000_000_000 + start * 1_000_000_000
            rows.append(dict(axis=axis, elapsed_s=start + t, cmd_rate_rad_s=target, angle_rad=response,
                             profile='stepped_sine', setting_id=setting, excitation_freq_hz=f, phase_elapsed_s=t,
                             command_tx_monotonic_ns=offset + round(tx_time * 1e9),
                             encoder_sample_monotonic_ns=offset + round(t * 1e9),
                             valid_encoder=int(k != 102), send_ok=1))
    write_csv(path, rows)
    return expected


def test_stepped_sine_uses_timestamps_and_discards_transients(tmp_path):
    path = tmp_path / 'stepped.csv'
    expected = write_stepped_sine(path)
    run = nyquist.read_sweep(path, *SIGNALS)
    result = nyquist.stepped_sine_response([run], discard_cycles=1)
    np.testing.assert_array_equal(result.frequency_hz, [1, 2, 4])
    np.testing.assert_allclose(result.gain, expected, rtol=1e-7)
    np.testing.assert_allclose(result.coherence, 1.0, atol=1e-10)
    np.testing.assert_array_equal(result.averages, [5, 5, 5])


def test_stepped_sine_coherence_uses_the_ensemble_of_cycles():
    t = np.arange(256) / 64
    u = np.cos(2 * np.pi * t)
    y = u + np.where(t.astype(int) % 2 == 0, 1, -1) * np.sin(2 * np.pi * t)
    run = nyquist.Sweep('pitch', t, t, u, y, [(1, 0, slice(None))], True)
    result = nyquist.stepped_sine_response([run], discard_cycles=0)
    assert result.gain[0] == pytest.approx(1 + 0j)
    assert result.coherence[0] == pytest.approx(0.5)
    assert result.averages[0] == 4
    with pytest.raises(ValueError, match='at least two complete'):
        nyquist.stepped_sine_response([run], discard_cycles=3)


def test_welch_recovers_delayed_gain_from_legacy_csv(tmp_path):
    pytest.importorskip('scipy')
    fs, delay, scale = 100, 3, 2
    u = np.random.default_rng(16).normal(size=6000)
    y = np.r_[np.zeros(delay), scale * u[:-delay]]
    path = tmp_path / 'step.csv'
    write_csv(path, [dict(elapsed_s=k / fs, axis='pitch', cmd_rate_rad_s=x, angle_rad=z)
                     for k, (x, z) in enumerate(zip(u, y))])
    run = nyquist.read_sweep(path, *SIGNALS)
    assert not run.stepped_sine
    result = nyquist.welch_response([run, run], nperseg=256)
    assert np.all((result.frequency_hz > 0) & (result.frequency_hz < fs / 2))
    i = np.argmin(abs(result.frequency_hz - 5))
    expected = scale * np.exp(-2j * np.pi * result.frequency_hz[i] * delay / fs)
    assert result.gain[i] == pytest.approx(expected, abs=0.025)
    assert result.coherence[i] > 0.99 and result.averages[i] == 90


def test_welch_does_not_stitch_across_missing_samples_or_report_one_window_coherence():
    pytest.importorskip('scipy')
    t = np.r_[np.arange(60), 100 + np.arange(60)] / 100
    u = np.cos(2 * np.pi * t)
    run = nyquist.Sweep('yaw', t, t, u, u, [], False)
    with pytest.raises(ValueError, match='at least two Welch windows'):
        nyquist.welch_response([run], nperseg=64)


def test_margins_log_interpolate_and_require_coherent_brackets():
    f = np.array([1, 2, 4, 8])
    mag_db = np.array([12, 4, -4, -12])
    phase_deg = np.array([-80, -140, -170, -190])
    loop = 10 ** (mag_db / 20) * np.exp(1j * np.deg2rad(phase_deg))
    margins = nyquist.stability_margins(f, loop, np.ones(4), 0.6)
    assert margins == pytest.approx(dict(phase_margin_deg=25, gain_margin_db=8,
                                         gain_crossover_hz=math.sqrt(8), phase_crossover_hz=math.sqrt(32)))
    margins = nyquist.stability_margins(f, loop, np.array([1, 1, 0.3, 1]), 0.6)
    assert all(value is None for value in margins.values())


def test_margins_find_increasing_gain_crossovers_and_smallest_margin():
    f = np.array([1, 2, 4, 8])
    mag_db = np.array([-6, 6, 3, -3])
    phase_deg = np.array([-110, -210, -270, -280])
    loop = 10 ** (mag_db / 20) * np.exp(1j * np.deg2rad(phase_deg))
    margins = nyquist.stability_margins(f, loop, np.ones(4), 0.6)
    assert margins['phase_margin_deg'] == pytest.approx(20)
    assert margins['gain_crossover_hz'] == pytest.approx(math.sqrt(2))
    assert margins['gain_margin_db'] == pytest.approx(-2.4)


def test_cli_writes_frf_margins_and_headless_plots(tmp_path):
    pytest.importorskip('matplotlib')
    path = tmp_path / 'stepped.csv'
    expected = write_stepped_sine(path)
    output = tmp_path / 'results'
    assert nyquist.main([str(path), '--output-dir', str(output), '--loop-gain', '0.5']) == 0
    report = json.loads((output / 'margins.json').read_text(encoding='utf-8'))
    assert report['axis'] == 'yaw' and report['method'] == 'stepped_sine'
    assert report['loop_gain'] == 0.5 and 1 < report['gain_crossover_hz'] < 2
    assert 2 < report['phase_crossover_hz'] < 4
    with (output / 'frf.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [float(r['omega_rad_s']) for r in rows] == pytest.approx(2 * np.pi * np.array([1, 2, 4]))
    assert [complex(float(r['G_real']), float(r['G_imag'])) for r in rows] == pytest.approx(expected)
    for name in ('bode.png', 'nyquist.png'):
        data = (output / name).read_bytes()
        assert data[:8] == b'\x89PNG\r\n\x1a\n' and len(data) > 1000


def test_cli_rejects_blending_axes(tmp_path, capsys):
    yaw, pitch = tmp_path / 'yaw.csv', tmp_path / 'pitch.csv'
    write_stepped_sine(yaw)
    write_stepped_sine(pitch, axis='pitch')
    with pytest.raises(SystemExit) as error:
        nyquist.main([str(yaw), str(pitch), '--output-dir', str(tmp_path / 'report')])
    assert error.value.code == 2
    assert 'same axis' in capsys.readouterr().err
