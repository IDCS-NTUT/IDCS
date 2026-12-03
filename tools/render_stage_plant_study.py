"""Write the camera-stage study report and figures from the frozen results."""
from __future__ import annotations

import math

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
import numpy as np

from tools import analyze_sysid_nyquist as nyquist
from tools import fit_stage_plant_models as model
from tools import run_sysid_study_analysis as study

COLORS = ('#0072B2', '#D55E00', '#009E73', '#9B4F96')
GRAY = '#65727C'
DARK = '#26313B'
LAYOUT = {
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
    'axes.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': DARK, 'text.color': DARK, 'xtick.color': DARK, 'ytick.color': DARK,
    'grid.alpha': .25, 'grid.linewidth': .6, 'legend.fontsize': 8,
    'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
}


def number(value, digits=2):
    return '—' if value is None or not math.isfinite(value) else f'{value:.{digits}f}'


def pair(row, first, second, digits=2):
    return f"{number(row.get(first), digits)} / {number(row.get(second), digits)}"


def parameter_value(name, value):
    if name in ('tau_s', 'delay_s'):
        return f'{1000 * value:.2f} ms'
    if name in ('width_rad', 'gap_offset_rad'):
        return f'{1000 * value:.2f} mrad'
    if name == 'log_stiffness_ratio':
        return f'{value:.3f} ({math.exp(value):.2f}× stiffness ratio)'
    if name == 'wn_rad_s':
        return f'{value:.2f} rad/s ({value / (2 * np.pi):.2f} Hz)'
    if name == 'viscous_per_s':
        return f'{value:.3f} s⁻¹'
    if name in ('a_load_rad_s2', 'coulomb_rad_s2'):
        return f'{value:.3f} rad/s²'
    return f'{value:.3f}'


def amplitude_label(amplitude):
    return 'A → ∞' if amplitude is None else f'{amplitude:g} rad'


def margin_case_label(axis, row):
    if row.get('sine_run'):
        nominal = row['sine_run'].rsplit('-', 1)[-1].replace('p', '.')
        return f'{nominal} rad nominal sine (matched)'
    if axis == 'pitch' and row['amplitude_rad'] == .06:
        return '60 mrad fixed (extra)'
    return amplitude_label(row['amplitude_rad'])


def pitch_load_fit(pitch):
    selection = pitch['selection']
    selected = selection['selected']
    if 'a_load_rad_s2' in selected['values']:
        return selected
    scores = {row['model']: row['mean_rmse_rad_s'] for row in selection['candidates']}
    return min((fit for fit in selection['other_full_train_fits'] if 'a_load_rad_s2' in fit['values']),
               key=lambda fit: scores[fit['model']])


def data_sufficiency(summary):
    pitch, yaw = (summary['axes'][axis] for axis in ('pitch', 'yaw'))
    small_sine = pitch['holdout']['pitch-sine-0p05']['sine']
    small_misses = sum(row['resolved'] and abs(as_complex(row['predicted_stage'])) < 1e-9 for row in small_sine)
    load = pitch_load_fit(pitch)
    load_status = load['unsupported'].get('a_load_rad_s2', 'Signed load supported within the fit')
    cases = []
    for axis, result in (('Pitch', pitch), ('Yaw', yaw)):
        selected = result['selection']['selected']
        fixed = selected['fixed']
        weak = selected['unsupported']
        for name, label, evidence in (
            ('width_rad', 'effective clearance',
             'Four slow-ramp runs show bounded, repeating rest offsets.' if axis == 'Pitch' else
             'Repeat controlled reversals with direct stage angle.'),
            ('wn_rad_s', 'contact natural frequency', 'Repeat sweeps across the resonance at matched motor amplitudes.'),
            ('zeta', 'contact damping', 'Use synchronized stage angle and force to separate contact and stage drag.'),
            ('viscous_per_s', 'viscous drag', 'Repeat reversals and ring-down at several speeds.'),
            ('coulomb_rad_s2', 'Coulomb/stiction', 'Measure breakaway force and repeat low-rate ramps.'),
            ('delay_s', 'separate stage delay', 'Calibrate absolute IMU and encoder timing independently.'),
        ):
            if name in fixed:
                assessment = 'Fixed by assumption'
            elif name in weak:
                assessment = 'Weak within this model'
            elif name in selected['values']:
                assessment = 'Supported within this model'
            else:
                assessment = 'Omitted by train-only selection'
            cases.append((f'{axis} {label}', assessment, evidence))
    return [
        ('Encoder/IMU direction and relative timing', 'Supported',
         'Training correlations and acquisition clocks. Absolute timing still needs a shared reference.'),
        *cases,
        ('Pitch model across steps and small sines',
         f'Clearance model misses {small_misses} resolved small-sine fundamentals' if small_misses else
         'Weak across profiles',
         'The fused IMU captures stroke displacement. An independent angle reference would resolve fast flank transitions.'),
        ('Pitch constant load', load_status,
         'The fitted acceleration represents torque divided by stage inertia. Independent applied torque would separate load from friction.'),
        ('Pitch gravity / centre dependence', 'Open',
         'The three training centres span about 8°. This study uses one constant across that span.'),
        ('Pitch contact state at segment start', 'Measured up to a fitted common offset',
         'Fused angle minus gain-scaled encoder in the count frame. The bootstrap interval is conditional on the model.'),
        ('Pitch fused stage angle', 'Gravity-referenced at rest',
         'Rest and stroke checks use the same IMU. An independent angle sensor would qualify accuracy during fast motion.'),
        ('Pitch model generalization', pitch_acceptance(summary)[1],
         'Compare centred and state-informed encoder replay against twice the yaw step RMSE.'),
        ('Yaw sticking', 'Observed in the training ramp',
         'Repeat low-rate strokes near breakaway at several clearances.'),
        ('Yaw sine response', 'Three resolved frequencies',
         'The 0.25 rad nominal run resolves 0.2–0.7 Hz near 0.125 rad of motor motion. Smaller runs are unresolved.'),
        ('Amplitude-dependent loop margins', 'Limited to matched crossover bands',
         'Measure the FRF around both crossings at fixed motor amplitude and with synchronized camera latency.'),
    ]


def margin_cell(row):
    values = []
    for key, in_band in (('phase_margin_deg', 'pm_in_band'), ('gain_margin_db', 'gm_in_band')):
        value = row[key]
        values.append(number(value) + ('†' if value is not None and not row[in_band] else ''))
    return ' / '.join(values)


def margin_reference(axis, result, row):
    if axis != 'pitch' or not row.get('sine_run'):
        return row['empirical_70ms']
    points = result['holdout'][row['sine_run']]['sine']
    f = np.array([point['frequency_hz'] for point in points])
    response = np.array([as_complex(point['measured']) for point in points])
    resolved = np.array([point['resolved'] for point in points])
    loop = study.loop_response(response, f, row['kp'], row['delay_ms'])
    return nyquist.stability_margins(f, loop, resolved, 1.)


def margin_table(summary):
    lines = ['| Axis / motor amplitude | Kp (1/s) | 50 ms | 70 ms | 90 ms | Legacy at 70 ms | Measured at 70 ms |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for axis, result in summary['axes'].items():
        margins = result['margins']
        for row in margins:
            if row['delay_ms'] != 70:
                continue
            amplitude, kp = row['amplitude_rad'], row['kp']
            refs = [item for item in margins if item['amplitude_rad'] == amplitude and item['kp'] == kp
                    and item.get('sine_run') == row.get('sine_run')]
            values = [margin_cell(item) for item in refs]
            baseline = pair(row['baseline'], 'phase_margin_deg', 'gain_margin_db')
            empirical = pair(margin_reference(axis, result, row) or {}, 'phase_margin_deg', 'gain_margin_db')
            lines.append(f'| {axis.title()} {margin_case_label(axis, row)} | {kp:g} | '
                         + ' | '.join(values) + f' | {baseline} | {empirical} |')
    return lines


def ratio_rows(axis, ratios, keys):
    groups = ratios['groups']
    for neg, pos in zip(groups[::2], groups[1::2]):
        lo, hi = neg['rate_band']
        band = f'≤ {hi:g}' if not lo else f'({lo:g}, {hi:g}]'
        cells = [f"{number(neg[key])} / {number(pos[key])}" for key in keys]
        yield f"| {axis} | {band} | {neg['n']} / {pos['n']} | " + ' | '.join(cells) + ' |'


def margin_comparison(summary):
    lines = []
    for axis, result in summary['axes'].items():
        for row in result['margins']:
            if row['delay_ms'] != 70:
                continue
            ref = margin_reference(axis, result, row)
            if ref is None:
                continue
            old = row['baseline']
            columns = [f'{axis.title()} {margin_case_label(axis, row)}', f"{row['kp']:g}"]
            for field in ('gain_crossover_hz', 'phase_crossover_hz'):
                columns.append(' / '.join(number(x[field], 3) for x in (old, row, ref)))
            for field in ('phase_margin_deg', 'gain_margin_db'):
                delta = None if row[field] is None or ref[field] is None else row[field] - ref[field]
                columns.append(number(delta))
            lines.append('| ' + ' | '.join(columns) + ' |')
    return lines


def margin_observations(summary):
    yaw = summary['axes']['yaw']['margins']
    yaw_ref = next(row for row in yaw if row['delay_ms'] == 70 and row['amplitude_rad'] == .12 and row['kp'] == 3)
    phase = 'phase_margin_deg'
    gain_cross = 'gain_crossover_hz'
    phase_cross = 'phase_crossover_hz'
    observations = []
    empirical = yaw_ref['empirical_70ms']
    if empirical and yaw_ref[phase] is not None and empirical[phase] is not None:
        observations.append(f"At 70 ms and yaw Kp 3, the 0.12 rad estimate gives "
                            f"{number(yaw_ref[phase])}° versus {number(empirical[phase])}° empirically. "
                            f"The model unity crossover is {number(yaw_ref[gain_cross], 3)} Hz. "
                            f"Its gain margin uses a phase crossing at {number(yaw_ref[phase_cross], 3)} Hz, "
                            "above the resolved yaw sine range.")
    return observations


def markdown(summary):
    axes = summary['axes']
    lines = [
        '# Camera-stage system identification with backlash and inertia', '',
        'The 2026-12-02 sweeps and 2026-12-03 pitch ramps use 128 microsteps and F5 acceleration byte 230. '
        'The stage is driven either by measured encoder angle or by the frozen discrete F5-limit model. '
        'Recorded IMU acquisition times are corrected for the 5.9 ms filter delay. '
        'Pitch uses a forward-only complementary filter with gyro bias tracking, tilt and rotation-induced '
        'acceleration compensation. Yaw retains its gyro projection and per-recording late-rest bias correction.', '',
        '## Fixed split and train-only model selection', '',
        '| Axis | Training | Holdout |', '|---|---|---|',
        *(f"| {a.title()} | {', '.join(summary['train'][a])} | {', '.join(summary['held_out'][a])} |"
          for a in axes),
        '', 'The yaw 0.05 and 0.12 rad nominal sines are unresolved. '
        'Both axes were frozen before any holdout replay. Fivefold blocked CV uses whole step-and-settle '
        'and ramp-and-settle groups plus contiguous 2 s chirp blocks. Each recording has equal weight. '
        'Pitch replays each block independently with measured initial state. Yaw carries simulated state across blocks. '
        'The historical pitch gain + lag comparison uses its original two training recordings.', '',
        'The contact model uses relative angle δ = scale × motor angle − stage angle. '
        'For yaw, the static gap offset is absorbed into the unobserved stage origin. For pitch, the '
        'shared gap offset is fitted on the training split. Initial displacement is fused stage angle '
        'minus the fitted gain times absolute encoder angle minus the fitted offset. The encoder angle '
        'uses the signed starting count plus the recorded relative angle, interpolated onto the IMU clock. '
        'Elastic flank penetration is '
        'retained. The bias-corrected fused gyro supplies initial rate. The centred replay starts '
        'each segment at zero displacement and rate. The state-informed F5 replay also observes '
        'the initial encoder and uses the F5 model to drive the segment thereafter. '
        'Outside the clearance, the contact spring and dashpot act on signed penetration and its derivative. '
        'Stage drag is inertia-normalized. The Coulomb term caps its impulse at the momentum required for sticking, '
        'and a signed constant load term represents torque divided by inertia. '
        'The state is integrated at 1 ms or finer and sampled at IMU acquisition times. '
        'Pitch compares symmetric contact with Coulomb, adds constant load, and adds load with viscous drag. '
        'Each is evaluated with a free contact frequency and with the historical 2 Hz reference.', '',
        'For each pitch candidate, the fused objective uses segment-relative angle and bias-corrected '
        'rate residuals. The gyro-rate objective uses the original rest-debiased gyro rate. Both train '
        'from measured initial state and are evaluated on the same held-back fused angle and rate. The '
        'joint validation RMS weights the angle divided by 0.25 s and the rate equally. The reference '
        'with the smaller joint fold mean is chosen per candidate. The one-standard-error cutoff is set '
        'by the best identifiable candidate, with structural parameter count and then joint fold RMSE '
        'selecting within the cutoff. When contact damping is weak, the restricted alternatives use no '
        'contact damping with supported stage drag, or the flat second-order reference ζ = 1/√2.', '',
        '| Axis | Candidate | Parameters + nuisance | Fused target CV (rad/s equiv.) | '
        'Gyro-rate fit on fused CV (rad/s equiv.) | Fit used |',
        '|---|---|---:|---:|---:|---|',
    ]
    for axis, result in axes.items():
        selection = result['selection']
        for row in selection['candidates']:
            label = row['model']
            if label == selection['selected']['model']:
                label = f'**{label}**'
            references = row.get('fits_by_reference')
            rms_keys = ('mean_rmse_rad_s', 'se_rmse_rad_s')
            def cv_text(trial):
                return ' ± '.join(f'{trial[key]:.4f}' for key in rms_keys)
            fused, gyro = ((cv_text(references['fused']), cv_text(references['gyro_rate']))
                           if references else ('—', cv_text(row)))
            lines.append(f"| {axis.title()} | {label} | {row['parameters']} + {row['nuisance_parameters']} | "
                         f"{fused} | {gyro} | {row.get('fit_reference', 'gyro_rate')} |")
    for axis, result in axes.items():
        sel = result['selection']
        lo, hi = sel['training_band_hz']
        cutoffs = f"The overall cutoff is {sel['overall_one_se_threshold_rad_s']:.4f} rad/s."
        if axis == 'yaw':
            cutoffs = f"The contact cutoff is {sel['one_se_threshold_rad_s']:.4f} rad/s. {cutoffs}"
        lines.extend(['', f"**{axis.title()}.** The coherent training band is {lo:.2f}–{hi:.2f} Hz. "
                      f"{cutoffs} Overall CV prefers **{sel['overall_preferred']}** "
                      f"with the **{sel['selected'].get('fit_reference', 'gyro_rate')}** fit."])
    lines.extend([
        '', '### Selected stage parameters', '',
        'Intervals are 95% percentile intervals from 120 within-recording block-bootstrap refits. '
        'They are conditional on this model and the motor measurements. Parameters at search bounds '
        'or outside the coherent excitation band are weak. Fixed entries report the value used in '
        'the refit. The full intervals of unrestricted trials are in the summary JSON.', '',
        '| Axis | Parameter | Estimate | 95% interval | Identifiability |', '|---|---|---:|---:|---|',
    ])
    notes = []
    for axis, result in axes.items():
        selection = result['selection']
        selected = selection['selected']
        keys = [*selected['interval_95'], *selected['fixed']]
        for key in keys:
            value = (selected['values']['initial_fractions'][key.split(':', 1)[1]]
                     if key.startswith('initial:') else selected['values'][key])
            interval = ' to '.join(parameter_value(key, x) for x in selected['interval_95'].get(key, ())) or '—'
            status = 'Fixed' if key in selected['fixed'] else selected['unsupported'].get(key, 'Supported within fit')
            lines.append(f'| {axis.title()} | {key} | {parameter_value(key, value)} | {interval} | {status} |')
        for trial in selection['other_full_train_fits']:
            for key in sorted(set(trial['unsupported']) & {'wn_rad_s', 'zeta', 'delay_s', 'a_load_rad_s2'}):
                interval = ' to '.join(parameter_value(key, x) for x in trial['interval_95'][key])
                notes.extend(['', f"{axis.title()} trial {trial['model']} gave {key} interval {interval}. "
                              f"{trial['unsupported'][key].capitalize()}."])
    lines.extend(notes)
    load_fit = pitch_load_fit(axes['pitch'])
    load = load_fit['values']['a_load_rad_s2']
    fraction = load / load_fit['values']['coulomb_rad_s2']
    interval = ' to '.join(parameter_value('a_load_rad_s2', x) for x in load_fit['interval_95']['a_load_rad_s2'])
    status = load_fit['unsupported'].get('a_load_rad_s2', '95% interval resolves the load sign')
    lines.extend(['', f"Pitch load in **{load_fit['model']}** is **{load:+.3f} rad/s²** "
                  f"(95% interval {interval}), or **{fraction:+.2f}×** the Coulomb torque. "
                  f"{status.capitalize()}."])
    lines.extend([
        '', '## Settled displacement and contact dynamics', '',
        'After settling, a unit-scale rigid drive or linear lag gives equal stage and motor displacement. '
        'A constant gain scales every settled stroke by the same factor. Pure play can leave the stage '
        'behind on a monotone stroke and cannot carry the stage past the motor’s displacement. '
        'A stage with inertia can coast through the gap at a fast stop and settle with a different '
        'gap position. The high-rate pitch ratios and the rate dependence on both axes distinguish '
        'these mechanisms. Encoder and gyro data here do not uniquely establish the contact law.', '',
        'The review’s ratio table shows the same qualitative pattern. The recomputed values below '
        'use the explicitly defined rest windows and aggregation and differ from some of the reviewed values.', '',
        'Ratios are means of signed stroke ratios, with negative / positive command directions shown '
        'in each cell. Step displacement uses pre-stroke and end-of-settle 100 ms angle medians. '
        'Pitch uses fused angle. Yaw uses the integral of bias-corrected gyro rate. Each simulated ratio '
        'uses the motor displacement of its own predictor.', '',
        '| Recording | Absolute command rate (rad/s) | Strokes (− / +) | Measured stage / motor (− / +) |',
        '|---|---:|---:|---:|',
    ])
    for axis, result in axes.items():
        lines.extend(ratio_rows(f'{axis.title()} train', result['train_displacement_ratios'], ('measured',)))
        holdout = result['holdout'][f'{axis}-steps-valid']
        lines.extend(ratio_rows(f'{axis.title()} holdout', holdout['displacement_ratios'], ('measured',)))
    lines.extend([
        '', '## Independent holdout', '',
        'Both pitch replays score angle displacement from each segment start. Pitch rate scores use '
        'samples within the step-and-settle or ramp-and-settle windows. Yaw rate scores use the whole recording. '
        'VAF is 100 × (1 − residual variance / measured variance).', '',
        '| Recording | Model | Input | Rate RMSE (rad/s) | Angle RMSE (mrad) | Rate VAF (%) | Angle VAF (%) |',
        '|---|---|---|---:|---:|---:|---:|',
    ])
    sensitivity = []
    for name in ('pitch-steps-valid', 'pitch-ramp-c15b', 'yaw-steps-valid'):
        axis = name.split('-', 1)[0]
        holdout = axes[axis]['holdout'][name]
        replays = [('Legacy', 'baseline_time'), ('Selected centre' if axis == 'pitch' else 'Selected', 'time')]
        if axis == 'pitch':
            replays.append(('Selected state-informed', 'state_informed_time'))
        for label, key in replays:
            for kind, input_label in (('stage', 'Encoder'), ('chained', 'F5 command')):
                rate, angle = (holdout[key][f'{kind}_{field}'] for field in ('rate', 'angle'))
                lines.append(f"| {name} | {label} | {input_label} | {rate['rmse']:.4f} | "
                             f"{1000 * angle['rmse']:.2f} | {number(rate['vaf_pct'], 1)} | "
                             f"{number(angle['vaf_pct'], 1)} |")
        if axis == 'pitch':
            continue
        flank = holdout['initial_flank_sensitivity']
        sensitivity.append(f"{name} flank starts give encoder rate RMSE "
                           f"{flank[0]['stage_rate']['rmse']:.4f} / {flank[1]['stage_rate']['rmse']:.4f} rad/s")
    lines.extend([
        '', '. '.join(sensitivity) + '.', '',
        '| Axis | Absolute command rate (rad/s) | Strokes (− / +) | Measured | Legacy encoder | '
        'Legacy F5 | Contact encoder | Contact F5 |', '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for axis, result in axes.items():
        run = result['holdout'][f'{axis}-steps-valid']
        lines.extend(ratio_rows(axis.title(), run['displacement_ratios'],
                                ('measured', 'old_encoder', 'old_command', 'new_encoder', 'new_command')))
    lines.extend(['', '| Run | Frozen F5 rate RMSE (rad/s) | Frozen F5 angle RMSE (mrad) |',
                  '|---|---:|---:|'])
    for axis, result in axes.items():
        for name, holdout in result['holdout'].items():
            if 'motor_validation' not in holdout:
                continue
            motor = holdout['motor_validation']['axes'][axis]['metrics']
            lines.append(f"| {name} | {motor['omega_rmse']:.4f} | {1000 * motor['theta_rmse']:.2f} |")
    lines.extend(pitch_candidate_holdout(axes))
    lines.extend(pitch_fusion_table(summary))
    lines.extend(pitch_ramp_tables(axes['pitch']))
    if 'ramp' in axes['yaw']:
        ramp = axes['yaw']['ramp']['current']
        lines.extend(['', f"At 0.05 rad/s commanded on the training yaw ramp, the measured and modeled "
                      f"stuck fractions are {ramp['0.05_rad_s_strokes']['measured_pct']:.1f}% and "
                      f"{ramp['0.05_rad_s_strokes']['predicted_pct']:.1f}%. Across all moving ramp "
                      f"samples they are {ramp['all_ramp']['measured_pct']:.1f}% and "
                      f"{ramp['all_ramp']['predicted_pct']:.1f}%."])
    lines.extend([
        '', '## Frequency validation', '',
        'Sine estimates use the measured motor amplitude and first harmonic of a simulated sinusoid. '
        'Command predictions replay the recorded commands through the frozen F5-limit motor and '
        'the nonlinear stage, then use the same dwell phasors as the data. '
        'Chirp predictions likewise replay the waveform before estimating the Welch response. '
        'Errors are modeled divided by measured, in dB and wrapped degrees. '
        'A dash denotes unresolved evidence or a zero predicted fundamental. Bode replay phase '
        'is shown when the replay fundamental is within 40 dB of the measured gain or stronger. '
        'The yaw describing-function plot uses full stage/motor −1/N for each measured and modeled '
        'point, numerical amplitude sweeps at the three resolved frequencies and the analytical '
        'pure-play locus in the same coordinates.', '',
        '| Sine run | Frequency (Hz) | Measured motor A (rad) | Legacy stage error (dB / °) | '
        'Contact stage error (dB / °) | Contact F5 error (dB / °) |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for result in axes.values():
        for run, data in result['holdout'].items():
            for row in data.get('sine', ()):
                if row['resolved']:
                    errors = [pair(row[key] or {}, 'gain_db', 'phase_deg') for key in (
                        'old_stage_error', 'stage_error', 'chained_error')]
                    lines.append(f"| {run} | {row['frequency_hz']:g} | {row['motor_amplitude_rad']:.4f} | "
                                 + ' | '.join(errors) + ' |')
    lines.extend([
        '', '| Chirp | Frequency (Hz) | Contact stage error (dB / °) | Contact F5 error (dB / °) |',
        '|---|---:|---:|---:|',
    ])
    for name, rows in (('Pitch train', axes['pitch']['train_chirp']),
                       ('Yaw holdout', axes['yaw']['holdout']['yaw-chirp-0p12']['chirp'])):
        for row in rows:
            if row['resolved']:
                stage, chain = (pair(row[key] or {}, 'gain_db', 'phase_deg')
                                for key in ('stage_error', 'chained_error'))
                lines.append(f"| {name} | {row['frequency_hz']:.3f} | {stage} | {chain} |")
    small = axes['pitch']['holdout']['pitch-sine-0p05']['sine']
    zero = sum(row['resolved'] and abs(as_complex(row['predicted_stage'])) < 1e-9 for row in small)
    if zero:
        resolved = sum(row['resolved'] for row in small)
        lines.extend(['', f'The pitch contact model predicts zero steady fundamental at {zero} of '
                      f'{resolved} resolved nominal 0.05 rad sine points. Their motor excursions can '
                      'fit inside its centered clearance. The measured stage still moves, which '
                      'limits a symmetric gap model fitted jointly to these steps and the chirp.'])
    lines.extend([
        '', '## Camera-loop margins', '',
        'Cells give PM (°) / GM (dB). In the fixed-amplitude scans, a dagger marks a crossover outside a '
        'band bracketed by adjacent resolved held-out sine frequencies within 10% of the stated amplitude. '
        'A dash means no crossover was found in the scan used for the row. '
        'The model scan multiplies the stage fundamental by the frozen motor moving-branch FRF '
        'and applies the stated camera delay. Continuous command replay retains the full F5 '
        'rate, travel and hold logic. The large-amplitude normalized limit removes clearance, '
        'Coulomb friction and load relative to the drive amplitude. These first-harmonic margins are '
        'conditional on motor amplitude. Where the scan finds multiple crossings, the table reports '
        'the corresponding margin closest to zero.', '',
        *margin_table(summary), '',
        'Each matched pitch row uses that December 2 stepped sine’s measured motor amplitude at every '
        'dwell, tabulated above. The model interpolates amplitude in log frequency and searches for '
        'crossovers only between adjacent resolved dwells. These reference margins follow the amplitudes '
        'along each recorded sweep. Measured pitch margins use fused-angle phasors at the resolved dwells. '
        'The 60 mrad fixed scan is an extra case. The yaw reference uses '
        'the 0.25 rad nominal recording (0.123–0.129 rad motor amplitude at the resolved points).', '',
        *margin_observations(summary), '',
        '| Case | Kp | Unity crossover (Hz), old / selected / empirical | '
        'Phase crossover (Hz), old / selected / empirical | Selected − empirical PM (°) | '
        'Selected − empirical GM (dB) |',
        '|---|---:|---:|---:|---:|---:|', *margin_comparison(summary),
        '', '## Data sufficiency', '', '| Element | Assessment | Evidence and remaining limits |',
        '|---|---|---|',
        *(f'| {label} | {status} | {evidence} |' for label, status, evidence in summary['data_sufficiency']),
        '', '## Figures and reproducibility', '',
        '- Pitch Bode and Nyquist. [PDF](pitch_bode_nyquist.pdf) · [PNG](pitch_bode_nyquist.png)',
        '- Yaw Bode and Nyquist. [PDF](yaw_bode_nyquist.pdf) · [PNG](yaw_bode_nyquist.png)',
        '- Yaw describing-function Nyquist. [PDF](describing_function_nyquist.pdf) · [PNG](describing_function_nyquist.png)',
        '- Held-out replay overlays. [PDF](plant_validation_overlays.pdf) · [PNG](plant_validation_overlays.png)',
        '- Held-out pitch ramp. [PDF](pitch_ramp_validation.pdf) · [PNG](pitch_ramp_validation.png)',
        '- [Complete per-fold, per-stroke and per-frequency results](summary.json)', '',
        'Run `python -m tools.fit_stage_plant_models <12-02-raw-directory> '
        '--pitch-ramp-dir <12-03-ramp-directory>`. The optional `--empirical-summary` argument defaults '
        'to ../analysis/summary.json relative to the raw directory.', '',
        f"Study wall time through figure export was {summary['wall_time_s']:.1f} s.", '',
    ])
    return '\n'.join(lines)


def pitch_acceptance(summary):
    axes = summary['axes']
    yaw = axes['yaw']['holdout']['yaw-steps-valid']['time']['stage_angle']['rmse']
    pitch = axes['pitch']['holdout']
    rows = [(name, pitch[name]['time']['stage_angle']['rmse'],
             pitch[name]['state_informed_time']['stage_angle']['rmse'])
            for name in ('pitch-steps-valid', 'pitch-ramp-c15b')]
    centre = all(row[1] <= 2 * yaw for row in rows)
    informed = all(row[2] <= 2 * yaw for row in rows)
    result = f"Centre {'passes' if centre else 'fails'}, state-informed {'passes' if informed else 'fails'}"
    return (yaw, rows), result


def pitch_candidate_holdout(axes):
    pitch = axes['pitch']
    selection = pitch['selection']
    steps, ramp = (pitch['holdout'][name] for name in ('pitch-steps-valid', 'pitch-ramp-c15b'))
    selected = selection['selected']['model']
    fits = {fit['model']: fit for fit in (selection['selected'], *selection['other_full_train_fits'])}
    lines = [
        '', '### Pitch candidate holdout angle RMSE', '',
        '| Candidate | Steps pure / state-informed (mrad) | c15b pure / state-informed (mrad) | '
        'Weak structural parameters |',
        '|---|---:|---:|---|',
    ]
    for candidate in selection['candidates']:
        name = candidate['model']
        a, b = (run['candidate_time'][name] for run in (steps, ramp))
        cells = [' / '.join(number(1000 * metrics[key]['stage_angle']['rmse'])
                            for key in ('centre', 'informed')) for metrics in (a, b)]
        weak = ', '.join(fits[name]['unsupported']) or '—'
        label = f'**{name}**' if name == selected else name
        lines.append(f'| {label} | ' + ' | '.join(cells) + f' | {weak} |')

    (yaw, rows), result = pitch_acceptance(dict(axes=axes))
    lines.extend(['', f'The yaw reference is **{1000 * yaw:.2f} mrad**, giving a two-times limit of '
                  f'**{2000 * yaw:.2f} mrad**.', '',
                  '| Encoder replay | Pure, gap centre | State-informed |',
                  '|---|---:|---:|'])
    for name, centre, informed in rows:
        lines.append(f'| {name} | {1000 * centre:.2f} mrad ({centre / yaw:.2f}×) | '
                     f'{1000 * informed:.2f} mrad ({informed / yaw:.2f}×) |')
    lines.extend(['', f'**≤ 2× yaw on both holdouts.** {result}.'])
    if any(max(centre, informed) > 2 * yaw for _, centre, informed in rows):
        lines.append('The remaining error warrants independent stage-angle measurements during motion and repeat '
                     'reversals at several positions to separate initial clearance from changing coupling or load.')
    return lines


def pitch_fusion_table(summary):
    fusion = summary['axes']['pitch']['fusion']
    c = fusion['calibration']
    lever_x, lever_z = fusion['estimated_lever_xz_m']
    lines = [
        '', '### Pitch IMU fusion checks', '',
        f"The fit-only calibration selected τ = **{c['tau_s']:.3g} s**, gyro scale **{c['gyro_scale']:.4f}**, "
        f"and a starting bias of {1000 * c['bias_rad_s']:+.3f} mrad/s. The forward filter tracks bias online "
        'within each recording. It downweights tilt when angular acceleration or the corrected acceleration '
        'norm indicates motion. Time-constant trials balance rest angle, fused stroke change and integrated '
        'bias-corrected gyro change against late-settle tilt.', '',
        f"The fitted sensor-frame lever (x, z) is **({100 * lever_x:+.1f}, {100 * lever_z:+.1f}) cm**. "
        f"Excluded-training-run acceleration RMS was {1000 * fusion['excluded_run_acceleration_rms_g']:.1f} milli-g "
        f"before and {1000 * fusion['excluded_run_corrected_acceleration_rms_g']:.1f} milli-g with lever correction. "
        f"The final estimator {'applies' if fusion['lever_applied'] else 'omits'} the fitted correction.", '',
        'Late-settle tilt is directly observed by the same accelerometer used by the filter. '
        'These gravity and stroke agreement checks do not measure independent dynamic angle error.', '',
        '| Recording | Split | Rests / strokes | Fused rest RMSE (mrad) | Fused / rest-debiased gyro / corrected gyro '
        'stroke RMSE vs tilt (mrad) |', '|---|---|---:|---:|---:|',
    ]
    keys = ('stroke_rmse_rad', 'gyro_stroke_rmse_rad', 'corrected_gyro_stroke_rmse_rad')
    for name, row in fusion['accuracy'].items():
        split = 'Fit' if name in summary['train']['pitch'] else 'Holdout'
        rest = number(None if row['rest_rmse_rad'] is None else 1000 * row['rest_rmse_rad'])
        changes = ' / '.join(number(None if row[key] is None else 1000 * row[key]) for key in keys)
        lines.append(f"| {name} | {split} | {row['rests']} / {row['strokes']} | {rest} | {changes} |")
    return lines


def pitch_ramp_tables(pitch):
    held_out = pitch['holdout']['pitch-ramp-c15b']['ramp']
    lines = [
        '', '### Pitch ramp reversal and rest checks', '',
        'Signed loss is the directed motor displacement minus the directed stage displacement '
        'between late-settle medians (last 100 ms). Each predictor uses its corresponding motor '
        'trace. The first stroke starts at the first common sample and has no pre-stroke gravity '
        'reference. A negative loss is a larger settled displacement of the stage than the motor.', '',
        '| Stroke | Command (rad/s) | Direction change | Gyro loss (mrad) | Tilt loss (mrad) | '
        'Fused loss (mrad) | Encoder model (mrad) | F5 command model (mrad) |',
        '|---:|---:|---|---:|---:|---:|---:|---:|',
    ]
    for row in held_out['strokes']:
        reversal = 'First' if row['reversal'] is None else 'Reversal' if row['reversal'] else 'Repeat'
        loss = [number(1000 * row[key], 1) if row[key] is not None else '—' for key in
                ('gyro_loss_rad', 'tilt_loss_rad', 'fused_loss_rad', 'encoder_model_loss_rad', 'command_model_loss_rad')]
        lines.append(f"| {row['stroke']} | {row['command_rad_s']:+.2f} | {reversal} | " + ' | '.join(loss) + ' |')
    lines.extend([
        '', 'Gravity tilt uses atan2(−acc_x, acc_z) at rests. Each stage-minus-motor series below '
        'uses its own first late settle as the common zero. The F5 column uses the simulated motor trace. '
        'These continuous replay diagnostics use their first rest as an origin.', '',
        '| Rest | Elapsed (s) | Tilt − encoder (mrad) | Gyro − encoder (mrad) | '
        'Selected stage − encoder (mrad) | Selected stage − F5 motor (mrad) |',
        '|---:|---:|---:|---:|---:|---:|',
    ])
    offsets = held_out['rest_offsets_rad']
    for i, rest in enumerate(held_out['rests']):
        cells = ' | '.join(number(1000 * offsets[key][i], 1)
                           for key in ('tilt', 'gyro', 'model_encoder', 'model_f5'))
        lines.append(f"| {i + 1} | {rest['time_s']:.2f} | {cells} |")

    ramps = [*pitch['training_ramps'].items(), ('pitch-ramp-c15b', held_out)]
    lines.extend([
        '', 'The primary rest RMSE compares changes between consecutive settles. '
        'The secondary RMSE measures all settles relative to the first.', '',
        '| Ramp | Split | Tilt − motor offset span (mrad) | '
        'Stroke tilt vs gyro / encoder model / F5 model (mrad) | '
        'Single-origin tilt vs gyro / encoder model / F5 model (mrad) |',
        '|---|---|---:|---:|---:|',
    ])
    for name, row in ramps:
        cells = [' / '.join(number(1000 * row[metric][key]['rmse'], 1)
                            for key in ('gyro', 'model_encoder', 'model_f5'))
                 for metric in ('rest_angle_scores', 'single_origin_rest_scores')]
        lines.append(f"| {name} | {'Holdout' if row is held_out else 'Train'} | "
                     f"{1000 * row['tilt_motor_offset_span_rad']:.1f} | " + ' | '.join(cells) + ' |')
    tilt, gyro, motor = (np.concatenate([row['rest_increments_rad'][key] for _, row in ramps])
                        for key in ('tilt', 'gyro', 'encoder'))
    gyro_fit, motor_fit = (np.polyfit(reference, tilt, 1) for reference in (gyro, motor))
    residual = np.sqrt(np.mean((tilt - np.polyval(gyro_fit, gyro))**2))
    lines.extend(['', f"With the 100 ms late-settle window, {len(tilt)} consecutive-rest intervals give a "
                  f"tilt-versus-gyro slope of {gyro_fit[0]:.3f} and {1000 * residual:.1f} mrad RMS regression "
                  f"residual. The tilt-versus-motor slope is {motor_fit[0]:.3f}."])
    return lines


def as_complex(item):
    return complex(np.nan, np.nan) if item is None else complex(item['real'], item['imag'])


def supported_lines(ax, x, y, supported, color, label):
    ax.plot(x, y, color=color, linewidth=1.3, linestyle='--', alpha=.7, label=label)
    if np.any(supported):
        ax.plot(x, np.where(supported, y, np.nan), color=color, linewidth=1.6)


def complex_frame(ax, xlim, ylim):
    ax.axhline(0, color='#B6BDC5', lw=.7, zorder=0)
    ax.axvline(0, color='#B6BDC5', lw=.7, zorder=0)
    ax.plot(-1, 0, marker='+', color=DARK, ms=9, mew=1.3, zorder=5)
    ax.set(xlim=xlim, ylim=ylim, xlabel='Real', ylabel='Imaginary')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)


def negative_phase(response):
    phase = np.full(len(response), np.nan)
    usable = np.isfinite(response) & (np.abs(response) > 0)
    phase[usable] = -np.mod(-np.angle(response[usable], deg=True), 360.)
    return phase


def plot_bode_nyquist(axis, result):
    spec = result['frequency_response']
    f = np.array(spec['frequency_hz'])
    cases = spec['cases']
    fig = plt.figure(figsize=(12.3, 9.5), layout='constrained')
    grid = fig.add_gridspec(4, 3, width_ratios=(1.4, 1.1, 1.7))
    mag = fig.add_subplot(grid[:2, :2])
    phase = fig.add_subplot(grid[2:, :2], sharex=mag)
    fig.suptitle(f'{axis.title()} camera-stage frequency response', fontsize=15, fontweight='bold')
    mag.set(title='F5 command rate to stage angle', ylabel='Gain (dB re 1 s)')
    phase.set(ylabel='Phase (°)', xlabel='Frequency (Hz)')
    for ax in (mag, phase):
        ax.set(xscale='log', xlim=(.14, 8))
        ax.grid(True, which='both')
    ticks = (.2, .4, .7, 1., 2., 4., 8.)
    phase.set_xticks(ticks, [f'{tick:g}' for tick in ticks])
    phase.xaxis.set_minor_formatter(NullFormatter())
    phase.set(ylim=(-360, 5), yticks=[-360, -270, -180, -90, 0])
    mag.tick_params(axis='x', which='both', labelbottom=False)

    for i, case in enumerate(cases):
        amplitude = case['amplitude_rad']
        chain = np.array([as_complex(v) for v in case['chained']])
        mask = np.zeros(len(f), dtype=bool)
        for lo, hi in case['evidence_bands_hz']:
            mask |= (f >= lo) & (f <= hi)
        label = margin_case_label(axis, case)
        magnitude, _ = nyquist.bode_values(chain)
        if not np.any(np.isfinite(magnitude)):
            label += ' (stuck)'
        supported_lines(mag, f, magnitude, mask, COLORS[i], label)
        angle = negative_phase(chain)
        angle[np.r_[False, abs(np.diff(angle)) > 180]] = np.nan
        supported_lines(phase, f, angle, mask, COLORS[i], label)
        ax = fig.add_subplot(grid[i, 2])
        complex_frame(ax, (-2.4, 1.1), (-1.4, 1.4))
        title = f'{label} · 70 ms' if axis == 'pitch' else f'{label} · 70 ms camera delay'
        ax.set_title(title, loc='left', fontweight='bold')
        for j, kp in enumerate(model.GAINS[axis]):
            loop = study.loop_response(chain, f, kp, 70)
            row = next(row for row in result['margins']
                       if row['amplitude_rad'] == amplitude and row.get('sine_run') == case.get('sine_run')
                       and row['delay_ms'] == 70 and row['kp'] == kp)
            supported_lines(ax, loop.real, loop.imag, mask, COLORS[j], f'{kp:g}   {margin_cell(row)}')
            ax.plot(loop.real, -loop.imag, color=COLORS[j], lw=.6, alpha=.35, ls='--')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), title='Kp   PM / GM', title_fontsize=8)
    mag.legend(loc='best', title='Motor amplitude (solid within evidence)', ncol=2)

    experiments = []
    if 'train_chirp' in result:
        experiments.append(('Train chirp', result['train_chirp'], 'o', GRAY))
    for run, hold in result['holdout'].items():
        if 'sine' in hold:
            amplitude = run.rsplit('-', 1)[-1].replace('p', '.')
            experiments.append((f'Sine {amplitude} rad nominal', hold['sine'], 'D',
                                COLORS[0] if amplitude == '0.05' else COLORS[3]))
        if 'chirp' in hold:
            experiments.append(('Holdout chirp', hold['chirp'], 'o', GRAY))
    for i, (name, points, marker, color) in enumerate(experiments):
        freq = np.array([p['frequency_hz'] for p in points])
        resolved = np.array([p['resolved'] for p in points], dtype=bool)
        measured = np.array([as_complex(p['measured']) for p in points])
        replay = np.array([as_complex(p['predicted']) for p in points])
        measured[~resolved] = replay[~resolved] = np.nan
        measured_gain, _ = nyquist.bode_values(measured)
        replay_gain, _ = nyquist.bode_values(replay)
        replay_phase = negative_phase(replay)
        replay_phase[replay_gain < measured_gain - 40] = np.nan
        for ax, obs, pred in ((mag, measured_gain, replay_gain), (phase, negative_phase(measured), replay_phase)):
            if np.any(resolved):
                ax.plot(freq[resolved], obs[resolved], ls='', marker=marker, markersize=4,
                        markerfacecolor='white', color=color, label=name)
                ax.plot(freq[resolved], pred[resolved], ls='', marker='+', markersize=5, color=color)
            if not np.all(resolved):
                ax.plot(freq[~resolved], np.full(sum(~resolved), .045 + i * .05),
                        transform=ax.get_xaxis_transform(), ls='', marker='x', ms=4, color=color,
                        label=name + ' unresolved' if not np.any(resolved) else None)
    handles, labels = phase.get_legend_handles_labels()
    phase.legend(handles[len(cases):], labels[len(cases):], loc='best',
                 title='Measured markers, replay +, unresolved ×', ncol=2, title_fontsize=8)
    return fig


def plot_describing(result):
    ratios = np.geomspace(.503, 60, 500)
    analytical = -1 / model.play_fundamental(ratios, 1.)
    points = [row for row in result['holdout']['yaw-sine-0p25']['sine'] if row['resolved']]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout='constrained')
    fig.suptitle('Yaw describing-function comparison', fontsize=15, fontweight='bold')
    data = [as_complex(row[key]) for row in points for key in ('measured_minus_inverse', 'numeric_minus_inverse')]
    data = [p for p in data if np.isfinite(p)]
    complex_frame(ax, (min([-4., *(p.real - .6 for p in data)]), max([1., *(p.real + .6 for p in data)])),
                  (min([-4., *(p.imag - .6 for p in data)]), max([1., *(p.imag + .6 for p in data)])))
    ax.plot(analytical.real, analytical.imag, color=DARK, lw=1.5, label='Analytical −1/N, pure play')
    for i, locus in enumerate(result['describing_loci']):
        curve = np.array([as_complex(point) for point in locus['minus_inverse']])
        ax.plot(curve.real, curve.imag, lw=1.1, color=COLORS[i], alpha=.85,
                label=f"Contact locus, {locus['frequency_hz']:g} Hz")
    for i, row in enumerate(points):
        measured, predicted = (as_complex(row[key])
                               for key in ('measured_minus_inverse', 'numeric_minus_inverse'))
        ax.plot(measured.real, measured.imag, ls='', marker='D', ms=5, mfc='white', mec=DARK,
                label='Measured stage, 0.25 rad nominal' if not i else None)
        ax.plot(predicted.real, predicted.imag, ls='', marker='x', ms=5, color=COLORS[i],
                label='Contact simulation at measured motor A' if not i else None)
        if np.isfinite(predicted):
            ax.plot((measured.real, predicted.real), (measured.imag, predicted.imag),
                    lw=.7, color=GRAY, alpha=.5)
        offset = (-34, -12) if i == 0 else (6, 8)
        ax.annotate(f"{row['frequency_hz']:g} Hz", (measured.real, measured.imag),
                    xytext=offset, textcoords='offset points', fontsize=8)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    return fig


def plot_overlays(overlays):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout='constrained', sharex='col')
    fig.suptitle('Independent step-and-settle replay', fontsize=15, fontweight='bold')
    for col, axis in enumerate(('pitch', 'yaw')):
        data = overlays[axis]
        t = data['time']
        old = data['baseline']
        _, _, measured, encoder, command = data['angles'] * 1000
        angle_plot, rate_plot = axes[:, col]
        angle_plot.set_title(axis.title(), loc='left', fontweight='bold')
        angle_plot.set_ylabel('Re-anchored stage angle (mrad)')
        rate_plot.set(ylabel='Stage angular rate (rad/s)', xlabel='Elapsed time (s)')
        for ax, signals in (
            (angle_plot, (measured, encoder, command, *(old['angles'][3:] * 1000))),
            (rate_plot, (data['stage_rate'], data['predicted_rate'], data['chained_rate'],
                         old['predicted_rate'], old['chained_rate'])),
        ):
            for lo, hi in data['settle']:
                ax.axvspan(lo, hi, color='#EDF1F4', lw=0)
            for y, label, color, style in zip(
                signals, ('Fused IMU' if axis == 'pitch' else 'Stage IMU', 'Selected / encoder',
                          'Selected / F5', 'Legacy / encoder', 'Legacy / F5'),
                (DARK, *COLORS), ('-', '-', '--', ':', '-.'),
            ):
                ax.plot(t, y, color=color, ls=style, lw=.85, label=label)
            if axis == 'pitch':
                if ax is angle_plot:
                    ax.scatter(t, 1000 * data['tilt_points'], s=6, color='#838383', label='Tilt at rest')
                    informed = 1000 * data['informed']['angles'][3]
                else:
                    informed = data['informed']['predicted_rate']
                ax.plot(t, informed, color='#6D378C', lw=.9, label='State-informed / encoder')
            ax.grid(True)
            ax.margins(x=0, y=.12)
    handles, _ = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles=handles + [Patch(facecolor='#EDF1F4', label='Settle')],
                      loc='lower left', ncol=2)
    return fig


def plot_pitch_ramp(data):
    fig, (angle, offset) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, layout='constrained')
    fig.suptitle('Held-out pitch reversal ramp', fontsize=15, fontweight='bold')
    time = data['time']
    motor, _, fused, encoder, command = data['stroke_angles'] * 1000
    rests = np.asarray(data['rest_time'])
    for ax in (angle, offset):
        for lo, hi in data['settle']:
            ax.axvspan(lo, hi, color='#EDF1F4', lw=0)
        ax.grid(True)
        ax.margins(x=.01, y=.12)
    for values, label, color, style in (
        (motor, 'Motor encoder', GRAY, ':'),
        (fused, 'Fused stage angle', DARK, '-'),
        (encoder, 'Model / encoder', COLORS[0], '-'),
        (command, 'Model / F5 command', COLORS[1], '--'),
    ):
        angle.plot(time, values, color=color, ls=style, lw=1, label=label)
    angle.plot(time, 1000 * data['informed'][3], color='#6D378C', lw=.9,
               label='State-informed / encoder')
    angle.scatter(time, 1000 * data['tilt_points'], s=8, color='#838383', label='Tilt at rest')
    full_motor, full_f5_motor, _, full_encoder, full_command, full_fused = data['angles'] * 1000
    for values, color, style in ((full_fused - full_motor, DARK, '-'),
                                 (full_encoder - full_motor, COLORS[0], '-'),
                                 (full_command - full_f5_motor, COLORS[1], '--')):
        offset.plot(time, values, color=color, ls=style, lw=1)
    offset.scatter(rests, 1000 * np.asarray(data['rest_offsets']['tilt']), color=COLORS[2], edgecolors='white',
                   linewidths=.4, s=28, zorder=5, label='Accelerometer at rest')
    angle.set_ylabel('Stroke-relative angle (mrad)')
    offset.set(ylabel='Stage − motor from first rest (mrad)', xlabel='Elapsed time (s)')
    handles, _ = angle.get_legend_handles_labels()
    angle.legend(handles=handles + [Patch(facecolor='#EDF1F4', label='Settle')], ncol=3)
    offset.legend()
    return fig


def figures(output, summary, overlays):
    with plt.rc_context(LAYOUT):
        pitch, yaw = (summary['axes'][axis] for axis in ('pitch', 'yaw'))
        builders = [
            ('pitch_bode_nyquist', lambda: plot_bode_nyquist('pitch', pitch)),
            ('yaw_bode_nyquist', lambda: plot_bode_nyquist('yaw', yaw)),
            ('describing_function_nyquist', lambda: plot_describing(yaw)),
            ('plant_validation_overlays', lambda: plot_overlays(overlays)),
            ('pitch_ramp_validation', lambda: plot_pitch_ramp(overlays['pitch_ramp'])),
        ]
        for name, build in builders:
            fig = build()
            fig.savefig(output / f'{name}.png', dpi=300)
            fig.savefig(output / f'{name}.pdf')
            plt.close(fig)
