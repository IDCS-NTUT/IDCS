import csv
import json
import math

import numpy as np
import pytest

from tools import run_sysid_study_analysis as study


OUTPUTS = {'summary.json', 'REPORT.md', 'pitch_bode_nyquist.png', 'yaw_bode_nyquist.png',
           'stage_vs_motor_coupling.png', 'describing_function_nyquist.png'}
DT = .02


def write_run(path, rows, *, role=None, **args):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if role or args:
        manifest = {'tool': 'jetson.tools.f5_response_sweep', 'ok': True,
                    'args': {'axis': rows[0]['axis'], **args}}
        if role:
            manifest['role'] = role
            manifest['actuation'] = 'f5_limit'
        path.with_suffix('.json').write_text(json.dumps(manifest), encoding='utf-8')


def row(axis, t, command, angle, rate, **extra):
    ns = 10_000_000_000 + round(t * 1e9)
    return dict(axis=axis, elapsed_s=t, cmd_rate_rad_s=command, cmd_rate_encoded_rad_s=command,
                angle_rad=angle, omega_rad_s=rate, encoder_dt_s=DT, valid_encoder=1, send_ok=1, omega_valid=1,
                encoder_sample_monotonic_ns=ns, command_tx_monotonic_ns=ns + 2_000_000, **extra)


def imu(axis, t, stage_rate, pitch):
    # ImuMount expects a raw tilt of -0.94 * pitch. Yaw is measured on both
    # x and z when the stage is tilted.
    raw_tilt = -.94 * pitch
    return dict(imu_t_ns=10_000_000_000 + round(t * 1e9),
                acc_x=math.sin(raw_tilt), acc_y=0, acc_z=math.cos(raw_tilt),
                gyro_x=-math.sin(pitch) * stage_rate if axis == 'yaw' else 0,
                gyro_y=stage_rate if axis == 'pitch' else 0,
                gyro_z=math.cos(pitch) * stage_rate if axis == 'yaw' else 0)


def write_steps(path, axis, commands, split):
    rows = []
    theta = omega = 0.
    for i, command in enumerate(commands):
        for j in range(42):
            t = (42 * i + j) * DT
            rows.append(row(axis, t, command, theta, omega, setting_id=i, profile='step',
                            accel_byte=40, phase='step', direction=1 if command > 0 else -1))
            omega = .73 * omega + .23 * command
            theta += DT * omega
    write_run(path, rows, role=split)


def write_chirp(path, axis):
    rows = []
    for i in range(900):
        t = i * DT
        phase = 2 * math.pi * (.5 * t + .5 * .22 * t ** 2)
        angle = .06 * math.sin(phase)
        rate = .06 * 2 * math.pi * (.5 + .22 * t) * math.cos(phase)
        rows.append(row(axis, t, rate, angle, rate, profile='chirp', **imu(axis, t, .8 * rate, -.3)))
    write_run(path, rows, chirp='0.5,4.5,18')


def write_sines(path, axis, excursion, gain, *, with_imu=True, manifest=True):
    rows = []
    # The negative real axis is crossed at sqrt(2) Hz in log-frequency.
    for setting, (f, plant) in enumerate([(1, complex(-.2, -.10)), (2, complex(-.2, .10))]):
        start = 8 * setting
        w = 2 * np.pi * f
        u = .8 * excursion / abs(plant)
        for j in range(round(5 / (f * DT))):
            elapsed = j * DT
            t = start + elapsed
            phasor = np.exp(1j * w * elapsed)
            angle = (plant * u * phasor).real
            rate = (1j * w * plant * u * phasor).real
            stage_rate = (1j * w * gain * plant * u * phasor * np.exp(1j * w * .005)).real
            sensor = imu(axis, t + .005, stage_rate, -.4) if with_imu else {}
            rows.append(row(axis, t, u * math.cos(w * (elapsed + .002)), angle, rate, profile='stepped_sine',
                            phase_elapsed_s=elapsed, setting_id=setting, excitation_freq_hz=f, **sensor))
    kwargs = dict(stepped_sine='1,2', sine_pos_amp=excursion) if manifest else {}
    write_run(path, rows, **kwargs)


def write_ramp(path, axis):
    rows = []
    stage = 0.
    for i in range(401):
        t = i * DT
        turn = t % 4
        motor = .1 * min(turn, 4 - turn)
        motor_rate = .1 if turn < 2 else -.1
        previous = stage
        stage = min(max(stage, motor - .02), motor + .02)
        rows.append(row(axis, t, motor_rate, motor, motor_rate, profile='step',
                        **imu(axis, t, (stage - previous) / DT, stage if axis == 'pitch' else -.4)))
    write_run(path, rows)


def assert_outputs(output):
    assert {path.name for path in output.iterdir()} == OUTPUTS
    for path in output.glob('*.png'):
        image = path.read_bytes()
        assert image[:8] == b'\x89PNG\r\n\x1a\n' and len(image) > 1000


def test_complete_study_on_both_axes(tmp_path):
    pytest.importorskip('scipy')
    pytest.importorskip('matplotlib')
    source = tmp_path / 'sweeps with spaces'
    source.mkdir()
    for axis in study.AXES:
        write_steps(source / f'{axis}_recording_a.csv', axis, [.5, -.7, .9, -.5, .6, -.8], 'train')
        scale = 1 if axis == 'pitch' else .4
        validation = [value * scale for value in (-.9, .6, -.5, .8, -.6, .7)]
        write_steps(source / f'{axis}_recording_b.csv', axis, validation, 'validation')
        write_ramp(source / f'{axis}_slow_ramp.csv', axis)
        write_chirp(source / f'{axis}_sweep.csv', axis)
        for amp, gain in zip(study.SINE_EXCURSIONS, (.5, .9, 1.5)):
            write_sines(source / f'{axis}_sine_{amp}.csv', axis, amp, gain, manifest=amp != .12)
    output = tmp_path / 'results'
    assert study.main([str(source), '--output-dir', str(output), '--nperseg', '128']) == 0
    assert_outputs(output)
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    assert not summary['notes']
    assert len(summary['inputs']) == 14
    assert summary['settings']['kp'] == list(study.KP)
    assert summary['settings']['extra_delay_ms'] == list(study.DELAYS_MS)
    for axis, report in summary['axes'].items():
        [step] = report['step_fits']
        assert step['train_csv'] == f'{axis}_recording_a.csv'
        assert step['fit']['parameters']['tau_s'] > 0
        assert len(step['fit']['model_comparison']) >= 3
        assert len(report['fitted_responses']) == len(step['fit']['model_comparison'])
        [validation] = step['validation']
        assert validation['csv'] == f'{axis}_recording_b.csv'
        assert validation['qualification']['independent_validation']
        assert validation['metrics']['theta_rmse'] < .025
        assert validation['acceptance']['max_omega_rmse_rad_s'] == .05
        assert ('yaw:validation_command_coverage' in validation['qualification']['failures']) == (axis == 'yaw')

        [ramp] = report['coupling']
        # The first stroke starts centered in the play, so the full trace's
        # stage range is 0.18 rad, including the initial zero.
        assert ramp['stage_over_motor'] == pytest.approx(.9, abs=.02)
        assert ramp['windup_pp_mrad'] == pytest.approx(40, abs=3)
        assert 17 < ramp['windup_rms_mrad'] < 22
        assert 13 < ramp['stuck_pct'] < 22
        assert ramp['reversal_play_width_mrad'] == pytest.approx(40, abs=3)
        assert ramp['unresolved_reversals'] == 1

        measured = report['measured_responses']
        assert len(measured) == 8
        assert {(r['kind'], r['source']) for r in measured} == {
            (kind, source) for kind in ('stepped_sine', 'chirp') for source in ('motor', 'stage')}
        assert all(len(r['margins']) == 18 for r in measured + report['fitted_responses'])
        stage_fr = next(r for r in measured if r['source'] == 'stage' and r['sine_excursion_rad'] == .12)
        assert stage_fr['gain_real'] == pytest.approx([-.18, -.18])
        assert stage_fr['gain_imag'] == pytest.approx([-.09, .09])
        motor_chirp = next(r for r in measured if r['source'] == 'motor' and r['kind'] == 'chirp')
        assert all(.5 <= f <= 4.5 for f, g in zip(motor_chirp['frequency_hz'], motor_chirp['gain_real']) if g is not None)

        describing = report['describing_function']
        assert len(describing['measurements']) == 6
        for point in describing['measurements']:
            excursion = point['nominal_excursion_rad']
            expected = dict(zip(study.SINE_EXCURSIONS, (.5, .9, 1.5)))[excursion]
            assert point['motor_amplitude_rad'] == pytest.approx(.8 * excursion)
            assert point['N_real'] == pytest.approx(expected)
            assert point['N_imag'] == pytest.approx(0, abs=1e-10)
            assert point['negative_inverse_real'] == pytest.approx(-1 / expected)
        [candidate] = [p for p in describing['harmonic_balance_candidates']
                       if p['kp'] == 5 and p['extra_delay_ms'] == 0]
        assert candidate['frequency_hz'] == pytest.approx(math.sqrt(2))
        assert candidate['motor_amplitude_rad'] == pytest.approx(.8 * (.12 + (.25 - .12) / 6))
        assert candidate['stage_amplitude_rad'] == pytest.approx(candidate['motor_amplitude_rad'])
        assert candidate['residual'] < 1e-6
    report = (output / 'REPORT.md').read_text(encoding='utf-8')
    assert 'Internal validation RMSE' in report and 'Harmonic-balance candidates' in report


def test_skips_optional_inputs_and_preserves_motor_only_data(tmp_path):
    pytest.importorskip('matplotlib')
    source = tmp_path / 'recordings'
    source.mkdir()
    write_sines(source / 'yaw_sine_120mrad.csv', 'yaw', .12, .9, with_imu=False, manifest=False)
    skipped = source / 'pitch_chirp.csv'
    write_chirp(skipped, 'pitch')
    skipped.with_suffix('.json').write_text('{"ok": false}', encoding='utf-8')
    output = tmp_path / 'results'
    assert study.main(['--input-dir', str(source), '--output-dir', str(output)]) == 0
    assert_outputs(output)
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    assert any('aborted run' in note for note in summary['notes'])
    assert any('no usable stage IMU' in note for note in summary['notes'])
    assert summary['axes']['pitch']['measured_responses'] == []
    yaw = summary['axes']['yaw']
    [response] = yaw['measured_responses']
    assert response['source'] == 'motor' and response['sine_excursion_rad'] == .12
    assert yaw['describing_function']['harmonic_balance_candidates'] == []
    assert yaw['coupling'] == []


def test_harmonic_balance_requires_coherence_and_bracketing():
    pytest.importorskip('scipy')
    points = {amp: {f: study.DescribingPoint(amp, plant, gain, 1., coherence, 5)
                    for f, plant in [(1, -.2 - .1j), (2, -.2 + .1j)]}
              for amp, gain, coherence in [(.05, .5, 1.), (.12, .9, .1), (.25, 1.5, 1.)]}
    assert study.predict_cycles(points, .6) == []
    points[.12][1].coherence = points[.12][2].coherence = 1.
    assert not any(p['kp'] == 1.5 and not p['extra_delay_ms'] for p in study.predict_cycles(points, .6))


def test_capture_names_and_coherent_gyro_below_noise_floor(tmp_path):
    path = tmp_path / 'yaw-sine-0p12.csv'
    write_sines(path, 'yaw', .12, .001, manifest=False)
    phase = tmp_path / 'phase0_microsteps.json'
    phase.write_text('[{"address": 1, "microsteps": 128}]', encoding='utf-8')
    notes = []
    [run] = study.discover(tmp_path, notes)
    assert not notes
    assert run.excursion == .12
    assert study.read_phase_checks(tmp_path, notes)[phase.name][0]['microsteps'] == 128
    motor = study.nyquist.read_sweep(path, study.COMMAND, study.ENCODER)
    stage = study.read_stage(path, motor, 1, 1).rate
    points = study.describing_points([(motor, stage, .004)], discard_cycles=1)
    assert points.keys() == {1, 2}
    assert all(p.coherence > .99 and not p.stage_motion_resolved for p in points.values())


def test_discrete_overlay_matches_the_fitted_recurrence():
    f = np.array([1., 25.])
    dt, pole, b, delay = .02, .7, .25, .035
    candidate = {'model': 'discrete-first-order', 'parameters': {'delay_s': delay},
                 'coefficients': {'dt_s': dt, 'c_omega': pole, 'c_u': b}}
    z = np.exp(2j * np.pi * f[0] * dt)
    expected = dt * b / ((z - pole) * (1 - 1 / z)) * np.exp(-2j * np.pi * f[0] * delay)
    actual = study.candidate_response(candidate, f)
    assert actual[0] == pytest.approx(expected)
    assert np.isnan(actual[1])
