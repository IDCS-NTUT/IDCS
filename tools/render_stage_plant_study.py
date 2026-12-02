"""Write the camera-stage study report and publication figures."""
from __future__ import annotations

import math

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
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
        return f'{1000*value:.2f} ms'
    if name in ('width_rad', 'snap_rad'):
        return f'{1000*value:.2f} mrad'
    if name == 'wn_rad_s':
        return f'{value:.2f} rad/s'
    return f'{value:.4f}'


def data_sufficiency(summary):
    return [
        ('IMU direction and relative timing', 'supported',
         'Encoder/gyro correlation and acquisition clocks. A shared timing pulse would quantify absolute sensor latency.'),
        ('Pitch sine coupling', 'supported',
         'Resolved sine fundamentals. Repeated fixed-amplitude sweeps would bound run-to-run variation.'),
        ('Pitch joint gain and effective lag', 'weakly supported',
         'Repeat steps and chirps at matched motor amplitudes to distinguish amplitude and rate effects.'),
        ('Separate pitch lag and delay', 'not supported by this data',
         'Calibrate absolute sensor latency and repeat wideband excitation with preserved stage amplitude.'),
        ('Pitch second-order dynamics', 'not supported by this data',
         'Excite past a candidate second corner or resonance with repeatable, resolved stage motion.'),
        ('Yaw effective play width', 'supported',
         'Repeat slow reversals with independently measured stage angle to distinguish clearance from windup.'),
        ('Yaw linear gain and lag across amplitudes', 'weakly supported',
         'Record broadband stage motion with actual motor excursion well above play.'),
        ('Yaw intermittent sticking', 'supported',
         'Encoder motion with near-zero gyro rate. Higher-rate stage angle and torque would identify the cause.'),
        ('Yaw stick-slip parameter', 'not supported by this data'
         if 'snap_rad' not in summary['axes']['yaw']['selection']['selected']['values'] else 'weakly supported',
         'Repeat sub-play reversals across several speeds with direct stage angle or torque.'),
        ('Yaw 0.05 and 0.12 rad sine response', 'not supported by this data',
         'Use direct stage angle and a finer amplitude sweep near breakaway.'),
        ('Yaw 0.25 rad sine through 0.7 Hz', 'supported',
         'Repeat above 0.7 Hz at a verified motor amplitude.'),
        ('Camera-loop margin estimates', 'weakly supported',
         'Measure the stage FRF densely around the crossovers with actual camera latency and motor amplitude.'),
        ('Yaw margins at 0.25 rad motor amplitude and the linear limit', 'not supported by this data',
         'Measure an FRF at 0.25 rad of actual motor motion and a separate high-amplitude linearization.'),
    ]


def margin_table(summary):
    lines = ['| Axis / motor amplitude | Kp (1/s) | 50 ms | 70 ms | 90 ms | Empirical 70 ms |',
             '|---|---:|---:|---:|---:|---:|']
    for axis, result in summary['axes'].items():
        margins = result['margins']
        for base in (row for row in margins if row['delay_ms'] == 70):
            amplitude, kp = base['amplitude_rad'], base['kp']
            label = 'Pitch' if axis == 'pitch' else ('Yaw, A → ∞' if amplitude is None else f'Yaw, A = {amplitude:g} rad')
            refs = [row for row in margins if row['amplitude_rad'] == amplitude and row['kp'] == kp]
            values = []
            for row in refs:
                pm, gm = row['phase_margin_deg'], row['gain_margin_db']
                a = '*' if pm is not None and not row['pm_in_band'] else ''
                b = '*' if gm is not None and not row['gm_in_band'] else ''
                values.append(f'{number(pm)}{a} / {number(gm)}{b}')
            empirical = pair(base['empirical_70ms'] or {}, 'phase_margin_deg', 'gain_margin_db')
            lines.append(f'| {label} | {kp:g} | ' + ' | '.join(values) + f' | {empirical} |')
    return lines


def markdown(summary):
    pitch, yaw = (summary['axes'][axis] for axis in ('pitch', 'yaw'))
    lines = [
        '# Camera-stage system identification', '',
        'The 2026-12-02 recordings use 128 microsteps and acceleration byte 230. The measured motor '
        'angle drives the stage fit. The unchanged discrete-f5-limit replay supplies the command-to-stage calculation.',
        '', '## Training design and model selection', '',
        '| Axis | Fit and model choice | Independent scoring |', '|---|---|---|',
    ]
    for axis in summary['axes']:
        lines.append(f"| {axis.title()} | {', '.join(summary['train'][axis])} | {', '.join(summary['held_out'][axis])} |")
    lines += [
        '', 'The yaw 0.05 and 0.12 rad sine runs are unresolved. Model structures and coefficients were frozen '
        'before loading the holdouts.', '',
        'The IMU acquisition clock is reconstructed from imu_t_ns on the shared monotonic clock. The '
        'recorded filter setting gives a 5.9 ms gyro group-delay correction. The CSV gyros already have their '
        'acquisition bias removed. We also subtract the median per-channel residual bias on late rest or '
        'settle rows (at least 250 ms into the phase with encoder speed at most 0.035 rad/s). Yaw uses '
        'the existing X/Z projection at the median gravity tilt. Summary JSON records each bias and sample count.',
        '', '| Axis | Pearson r, gyro X / Y / Z | Dominant channel |', '|---|---|---|',
    ]
    for axis, result in summary['axes'].items():
        imu = result['imu_mapping']
        values = ' / '.join(f'{value:+.3f}' for value in imu['pooled'])
        lines.append(f"| {axis.title()} | {values} | {imu['sign']:+d} × gyro {imu['channel'].upper()} |")
    lines += [
        '', 'We used fivefold blocked cross-validation on stage rate, with step-plus-settle groups and '
        'contiguous 2 s chirp blocks. Each recording contributes equally to the squared-error objective. '
        'We choose the simplest candidate within one standard error of the lowest mean fold RMSE, subject '
        'to identifiable parameters. The measured encoder trajectory is shape-preserving interpolated '
        'on a 5 ms grid. The filters and play carry their states across the run. The unknown starting '
        'yaw play state is initialized at the center of its clearance.',
        '', '| Axis | Candidate | Parameters | Fold mean ± SE (rad/s) |', '|---|---|---:|---:|',
    ]
    for axis, result in summary['axes'].items():
        selection = result['selection']
        for item in selection['candidates']:
            label = item['model']
            if label == selection['selected']['model']:
                label = '**' + label + '**'
            lines.append(f"| {axis.title()} | {label} | {item['parameters']} | "
                         f"{item['mean_rmse_rad_s']:.4f} ± {item['se_rmse_rad_s']:.4f} |")
    lines += [
        '', 'The second-order candidate is Kωₙ²/(s² + 2ζωₙs + ωₙ²), optionally multiplied by exp(−sd). '
        'The first-order candidate is K/(1 + τs). These filters act on motor rate or on the derivative '
        'of the yaw play output in angle. For the command-to-stage angle cascade, the command-to-motor '
        'angle response already includes the integrator.', '',
        '| Axis | Selected structure | Parameter | Estimate | 95% interval | Identifiable within model |',
        '|---|---|---|---:|---:|---|',
    ]
    for axis, result in summary['axes'].items():
        best = result['selection']['selected']
        for name, value in best['values'].items():
            lo, hi = best['interval_95'][name]
            lines.append(f"| {axis.title()} | {best['model']} | {name} | {parameter_value(name, value)} | "
                         f"{parameter_value(name, lo)} to {parameter_value(name, hi)} | Yes |")
    lines += [
        '', f"Intervals use {summary['settings']['bootstrap_replicates']} percentile block-bootstrap refits "
        'per candidate, resampled within each training recording. They are conditional on the model and '
        'exclude profile mismatch and error in the input angle. Intervals near search bounds, dynamic '
        'corners above the 4 Hz assessment band, and delays below 5 ms disqualify a parameter.', '',
    ]
    for axis, result in summary['axes'].items():
        for trial in result['selection']['other_full_train_fits']:
            if 'tau_s' not in trial['values'] or trial['delay_dynamic_correlation'] is None:
                continue
            delay, tau = (trial['interval_95'][key] for key in ('delay_s', 'tau_s'))
            lines += [f"{axis.title()} joint lag and delay trial gave {parameter_value('tau_s', tau[0])} to "
                      f"{parameter_value('tau_s', tau[1])} for lag and {parameter_value('delay_s', delay[0])} "
                      f"to {parameter_value('delay_s', delay[1])} for delay. Their bootstrap correlation was "
                      f"{trial['delay_dynamic_correlation']:+.2f}. "
                      + ('The delay interval reaches the grid resolution. ' if 'delay_s' in trial['unsupported'] else '')
                      + 'The fold scores favor the simpler specification under the one-standard-error rule.', '']
        training = ', '.join(f"{name} {item['rmse']:.3f} rad/s" for name, item in result['training_errors'].items())
        lines += [f"{axis.title()} training rate RMSE by recording was {training}.", '']
    ramp = yaw['ramp']
    low = ramp['current']['0.05_rad_s_strokes']
    legacy = ramp['legacy']
    full = ramp['current']['all_ramp']
    snap = next(item for item in yaw['selection']['candidates'] if item['model'].endswith('stick-slip'))
    snaps = [p['snap_rad'] for p in snap['fold_parameters']]
    lines += [
        f"The legacy yaw ramp diagnostic gives a swing ratio of {legacy['stage_over_motor']:.4f}, median "
        f"reversal travel of {legacy['reversal_play_width_mrad']:.1f} mrad and {legacy['stuck_pct']:.2f}% stuck "
        'across the full ramp (encoder rate at least 0.01 rad/s and gyro rate at most 0.005 rad/s). The '
        'published 68.5% refers to the full ramp. For the 0.05 rad/s commanded strokes after residual '
        f"bias removal, the measured stuck fraction is {low['measured_pct']:.1f}% versus {low['predicted_pct']:.1f}% "
        f"in the selected model. Across the full ramp the bias-corrected measurement is {full['measured_pct']:.1f}% "
        f"versus {full['predicted_pct']:.1f}% modeled.", '',
        'The yaw stick-slip trial adds one breakaway distance to the lag and play cascade. The simulated '
        'stage waits for extra travel and then slips by that distance. Its fold RMSE gives no improvement '
        f"over the simpler play cascade. Fold-wise breakaway estimates range from {1000*min(snaps):.1f} to "
        f"{1000*max(snaps):.1f} mrad. The near-complete sticking at 0.05 rad/s constrains travel to exceed "
        'the available motor excursion before motion becomes detectable, with limited evidence for an '
        'independent breakaway distance. Play width is effective travel. The ramp reversal diagnostic '
        'also depends on sensing and rate thresholds.', '',
        'The older 16-microstep study reported pitch gain 0.84, lag 60 ms and delay 14.5 ms, and yaw play '
        '68 mrad, lag 72 ms and delay 5 ms. The December recordings use a different microstep setting '
        'and sample distinct motion profiles. The stage gain and lag in the joint pitch fit are pulled '
        'by step transients and should be interpreted alongside the sine fundamentals and the profile-specific errors.',
        '', '## Independent holdout', '',
        'Stage-only replay takes measured encoder angle as input. Chained replay takes recorded F5 commands '
        'and initializes motor state once at the first accepted encoder sample. Stage state carries through '
        'all steps. Integrated stage angles share a new origin at each step-plus-settle start. VAF is '
        '100 × (1 − residual variance / measured variance). Segment angle metrics are in the JSON.',
        '', '| Run | Prediction input | Rate RMSE (rad/s) | Angle RMSE (mrad) | Rate VAF (%) | Angle VAF (%) |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for axis, result in summary['axes'].items():
        name = f'{axis}-steps-valid'
        for prefix, label in [('stage', 'Measured motor'), ('chained', 'F5 command')]:
            time = result['holdout'][name]['time']
            rate, angle = time[prefix + '_rate'], time[prefix + '_angle']
            lines.append(f"| {name} | {label} | {rate['rmse']:.4f} | {1000*angle['rmse']:.2f} | "
                         f"{number(rate['vaf_pct'], 1)} | {number(angle['vaf_pct'], 1)} |")
    lines += ['', '| Run | Motor rate rows | Motor rate RMSE (rad/s) | Motor angle RMSE (mrad) | Step gates passed |',
              '|---|---:|---:|---:|---|']
    for axis, result in summary['axes'].items():
        for name, hold in result['holdout'].items():
            if 'motor_validation' not in hold:
                continue
            val = hold['motor_validation']
            metrics = val['axes'][axis]['metrics']
            passed = ('Yes' if val['qualification']['qualified'] else 'No') if 'steps' in name else '—'
            lines.append(f"| {name} | {metrics['sample_count']} | {metrics['omega_rmse']:.4f} | "
                         f"{1000*metrics['theta_rmse']:.2f} | {passed} |")
    lines += [
        '', 'Continuous motor validation replays complete runs and re-anchors angle error every second. '
        'The F5 transition and step qualification thresholds are unchanged.',
        '', '### Held-out sine fundamentals', '',
        'Errors are modeled divided by measured, in dB and wrapped degrees. The model uses actual motor '
        'amplitude at each point. Sine stage motion must clear the gyro noise floor and both motor and stage '
        f"coherence must reach {model.COHERENCE:g}. Pitch median resolved stage/motor gain was "
        f"{pitch['pitch_median_stage_motor_sine_gain']:.4f} (12-02 result 0.8222). Yaw step stroke ratios "
        f"were {yaw['legacy_training_stroke_gain']:.4f} and "
        f"{yaw['holdout']['yaw-steps-valid']['legacy_stroke_gain']:.4f} for training and holdout.",
        '', '| Run | Frequency (Hz) | Motor amplitude (rad) | Stage coherence | Motor → stage error (dB / °) | '
        'Command → stage error (dB / °) |', '|---|---:|---:|---:|---:|---:|',
    ]
    for result in summary['axes'].values():
        for name, hold in result['holdout'].items():
            if name in model.UNRESOLVED:
                continue
            for row in hold.get('sine', []):
                stage = pair(row.get('stage_error') or {}, 'gain_db', 'phase_deg') if row['resolved'] else 'Unresolved'
                chain = pair(row.get('chained_error') or {}, 'gain_db', 'phase_deg') if row['resolved'] else 'Unresolved'
                lines.append(f"| {name} | {row['frequency_hz']:g} | {row['motor_amplitude_rad']:.4f} | "
                             f"{number(row['coherence'], 4)} | {stage} | {chain} |")
    lines += [
        '', 'Both small-amplitude yaw sine runs remain unresolved. In the describing-function figure, '
        'the paired measured points multiply raw −1/(stage/motor) by the modeled linear stage response. '
        'This puts the points and analytical play locus on the same scale as the linear loop. The raw '
        'and de-embedded comparisons are both shown below.', '',
        '| Yaw sine (Hz) | Measured raw −1/N | Model raw −1/N | Measured play −1/N | Model play −1/N |',
        '|---:|---:|---:|---:|---:|',
    ]

    def coordinates(z):
        return '—' if z is None else f"{z['real']:.3f} {z['imag']:+.3f}j"

    for row in yaw['holdout']['yaw-sine-0p25']['sine']:
        if row['resolved']:
            values = (coordinates(row.get(key)) for key in (
                'measured_minus_inverse', 'predicted_minus_inverse',
                'measured_minus_inverse_play', 'predicted_minus_inverse_play'))
            lines.append(f"| {row['frequency_hz']:g} | " + ' | '.join(values) + ' |')
    lines += [
        '', '### Held-out yaw chirp', '',
        'The chirp has varying motor amplitude. We use matched Welch estimators on the replay and '
        'measurement to score coherent bins.',
        '', '| Frequency (Hz) | Command / motor coherence | Motor → stage error (dB / °) | '
        'Command → stage error (dB / °) |', '|---:|---:|---:|---:|',
    ]
    chirp = yaw['holdout']['yaw-chirp-0p12']['chirp']
    for row in chirp:
        if row['resolved']:
            stage = pair(row.get('stage_error') or {}, 'gain_db', 'phase_deg')
            chain = pair(row.get('chained_error') or {}, 'gain_db', 'phase_deg')
            lines.append(f"| {row['frequency_hz']:.3f} | {pair(row, 'coherence', 'stage_coherence', 3)} | {stage} | {chain} |")
    n = sum(row['resolved'] for row in chirp)
    if not n:
        lines.append('| — | — | — | — |')
    lines += [
        '', f'{n} of {len(chirp)} swept-band bins meet the command-to-stage coherence threshold. '
        'Lower-coherence bins are marked separately in the figure.',
        '', '## Camera-loop margins', '',
        'Cells give PM (°) / GM (dB). Asterisks mark crossovers outside the matched evidence band or '
        'yaw amplitudes with no resolved matching excitation. An em dash means no supported crossing '
        'for the empirical estimate, or no crossing in the modeled 0.005–8 Hz band. The F5 response '
        'uses its frozen linear moving branch. Time-domain replay retains the rate deadband, directional '
        'gains, travel clamp and hold behavior. Yaw margins are first-harmonic estimates at fixed motor '
        'amplitude. A → ∞ is the formal linear limit. A yaw crossover is in the matched evidence band '
        'if it lies between resolved sine frequencies with motor amplitude within 10% of the assumed A. '
        'The empirical references use pitch 0.12 rad nominal and yaw 0.25 rad nominal. The resolved yaw '
        'motor amplitudes span 0.123–0.129 rad, so the measured yaw reference is shown beside the A = 0.12 rad model.',
        '', *margin_table(summary), '',
    ]
    fast = next(row for row in pitch['margins'] if row['delay_ms'] == 70 and row['kp'] == 7)
    reference = fast['empirical_70ms'] or {}
    lines += [
        f"At pitch Kp 7 and 70 ms, the cascade crosses unity at {number(fast['gain_crossover_hz'], 3)} Hz "
        f"versus {number(reference.get('gain_crossover_hz'), 3)} Hz in the measured sine FRF. "
        'At Kp 3–5, the stage fit has more low-frequency gain than the held-out 0.12 rad sine. '
        'Its crossover is therefore higher, and the effective lag further reduces phase margin. The '
        'Kp 7 unity crossover is nearly the same in both responses. The measured phase falls more steeply '
        'around it, giving the smaller empirical PM. Model GM is about 1.54 dB greater across all four gains. '
        'The modeled −180° crossover is at 1.33 Hz versus 1.21 Hz empirically and has smaller loop gain. '
        'The motor moving-branch approximation also misses the F5 amplitude dependence.', '',
        'Yaw play reduces fundamental gain and adds phase lag at finite amplitude. The independent '
        '0.25 rad sine resolves 0.2, 0.4 and 0.7 Hz. Evidence at other amplitudes and frequencies is sparse '
        'and cannot establish the modeled yaw margins.', '',
        '## Data sufficiency', '', '| Element | Assessment | Evidence or measurement to close the gap |',
        '|---|---|---|',
        *(f'| {label} | {status} | {measurement} |' for label, status, measurement in summary['data_sufficiency']),
        '', '## Figures and reproducibility', '',
        '- Pitch Bode and Nyquist. [PDF](pitch_bode_nyquist.pdf) · [PNG](pitch_bode_nyquist.png)',
        '- Yaw Bode and Nyquist. [PDF](yaw_bode_nyquist.pdf) · [PNG](yaw_bode_nyquist.png)',
        '- Describing-function Nyquist. [PDF](describing_function_nyquist.pdf) · [PNG](describing_function_nyquist.png)',
        '- Held-out replay overlays. [PDF](plant_validation_overlays.pdf) · [PNG](plant_validation_overlays.png)',
        '',
        'Run python -m tools.fit_stage_plant_models <raw-directory>. The optional --empirical-summary '
        'argument defaults to ../analysis/summary.json relative to the raw directory.', '',
    ]
    return '\n'.join(lines)



def as_complex(item):
    return complex(np.nan, np.nan) if item is None else complex(item['real'], item['imag'])


def figure_title(fig, title):
    fig.suptitle(title, fontsize=15, fontweight='bold', color=DARK)


def supported_lines(ax, x, y, mask, color, label, width=1.6):
    ax.plot(x, y, color=color, lw=width, ls='--', alpha=.55)
    ax.plot(x, np.where(mask, y, np.nan), color=color, lw=width, label=label)


def complex_frame(ax, limits):
    ax.axhline(0, color='#B6BDC5', lw=.7, zorder=0)
    ax.axvline(0, color='#B6BDC5', lw=.7, zorder=0)
    ax.plot(-1, 0, marker='+', color=DARK, ms=10, mew=1.5, zorder=5)
    ax.set(xlim=limits[0], ylim=limits[1], xlabel='Real', ylabel='Imaginary')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)


def plot_bode_nyquist(axis, result):
    f = model.GRID
    fixed, params = result['motor_model'], result['selection']['selected']['values']
    motor = study.candidate_response(fixed, f)
    scenarios = [None] if axis == 'pitch' else [.12, .25, None]
    stage = [motor * model.stage_response(params, f, np.inf if amp is None else amp) for amp in scenarios]
    bands = {row['amplitude_rad']: row['evidence_band_hz'] for row in result['margins']}
    scopes = [(f >= bands[amp][0]) & (f <= bands[amp][1]) if bands[amp] else np.zeros(len(f), dtype=bool)
              for amp in scenarios]
    titles = ['Stage cascade'] if axis == 'pitch' else ['A = 0.12 rad', 'A = 0.25 rad', 'A → ∞']
    fig = plt.figure(figsize=(12.25, 5.5 if axis == 'pitch' else 8.9), layout='constrained')
    columns = fig.add_gridspec(1, 2, width_ratios=[1, 1.22])
    left = columns[0].subgridspec(3, 1, height_ratios=[1, 1, .46 if axis == 'pitch' else .41])
    right = columns[1].subgridspec(len(stage), 1)
    mag = fig.add_subplot(left[0])
    phase = fig.add_subplot(left[1], sharex=mag)
    legend = fig.add_subplot(left[2])
    legend.axis('off')
    bode_axes = mag, phase
    mag.set_title('Command rate → angle', loc='left', fontweight='bold')
    mag.set_ylabel('Gain (dB re 1 s)')
    phase.set(ylabel='Phase (°)', xlabel='Frequency (Hz)')
    for ax in bode_axes:
        ax.set(xscale='log', xlim=(.1, 8))
        ax.grid(True, which='both')
        ax.xaxis.set_minor_formatter(NullFormatter())
    ticks = [.1, .2, .4, .7, 1, 2, 4, 8]
    phase.set_xticks(ticks, [f'{value:g}' for value in ticks])
    mag.tick_params(axis='x', which='both', labelbottom=False)
    for ax, values in zip(bode_axes, nyquist.bode_values(motor)):
        ax.plot(f, values, color=GRAY, lw=1.35, label='Frozen motor')
    for i, (line, label, mask) in enumerate(zip(stage, titles, scopes)):
        for ax, values in zip(bode_axes, nyquist.bode_values(line)):
            if mask.any():
                supported_lines(ax, f, values, mask, COLORS[i], label)
            else:
                ax.plot(f, values, color=COLORS[i], lw=1.45, ls='--', label=label + ' (formal)')

    sets = []
    if axis == 'pitch':
        sets.append(('Training chirp', result['train_chirp'], 'o', GRAY, True))
    for name, hold in result['holdout'].items():
        if 'sine' in hold and name not in model.UNRESOLVED:
            setting = name.rsplit('-', 1)[-1].replace('p', '.')
            sets.append((f'Held-out sine {setting} rad', hold['sine'], 's' if setting == '0.05' else 'D',
                         COLORS[2 if setting == '0.05' else 3], False))
        if 'chirp' in hold:
            sets.append(('Held-out chirp', hold['chirp'], 'o', GRAY, False))
    for label, points, marker, color, filled in sets:
        ff = np.array([point['frequency_hz'] for point in points])
        valid = np.array([point['resolved'] for point in points], dtype=bool)
        response = np.array([as_complex(point['measured']) for point in points])
        response[~valid] = np.nan
        for ax, values in zip(bode_axes, nyquist.bode_values(response)):
            if ax is phase and axis == 'yaw' and 'chirp' in label:
                values = (values + 360) % 360 - 360
            if valid.any():
                ax.plot(ff, values, ls='', marker=marker, ms=4.4, mec=color,
                        mfc=color if filled else 'white', label=label, zorder=4)
            if not valid.all():
                ax.plot(ff[~valid], np.full(sum(~valid), .04 if marker == 'o' else .085),
                        transform=ax.get_xaxis_transform(), ls='', marker='x', ms=4,
                        color=color, alpha=.7, zorder=4, label=label + ' unresolved')
    if axis == 'yaw':
        for level, name in enumerate(model.UNRESOLVED):
            points = result['holdout'][name]['sine']
            freq = [point['frequency_hz'] for point in points]
            for ax in bode_axes:
                ax.plot(freq, np.full(len(freq), .13 + level*.055), transform=ax.get_xaxis_transform(),
                        ls='', marker='x', ms=4, color=COLORS[level],
                        label=('0.05' if level == 0 else '0.12') + ' rad sine unresolved')
    handles, labels = phase.get_legend_handles_labels()
    extra = Line2D([], [], color=GRAY, ls='--', label='Extrapolated / no matched evidence')
    legend.legend(handles + [extra], labels + [extra.get_label()], loc='upper left', ncol=2, title='Unresolved crosses indicate frequency only', title_fontsize=8, borderaxespad=0.)

    circle = np.exp(1j * np.linspace(0, 2*np.pi, 400))
    for i, (amp, line, label) in enumerate(zip(scenarios, stage, titles)):
        ax = fig.add_subplot(right[i])
        complex_frame(ax, ((-2.3, 1.2), (-1.45, 1.45)))
        ax.plot(circle.real, circle.imag, ls=':', color='#929FAB', lw=1.)
        ax.set_title(f'{label} · 70 ms camera delay', loc='left', fontweight='bold')
        for j, kp in enumerate(model.GAINS[axis]):
            loop = study.loop_response(line, f, kp, 70)
            m = next(row for row in result['margins']
                     if row['amplitude_rad'] == amp and row['kp'] == kp and row['delay_ms'] == 70)
            a = '*' if m['phase_margin_deg'] is not None and not m['pm_in_band'] else ''
            b = '*' if m['gain_margin_db'] is not None and not m['gm_in_band'] else ''
            pm, gm = number(m['phase_margin_deg'], 1), number(m['gain_margin_db'], 1)
            annotation = f"Kp {kp:g}   {pm}°{a} / {gm}{b} dB"
            mask = scopes[i]
            if mask.any():
                supported_lines(ax, loop.real, loop.imag, mask, COLORS[j], annotation)
                ax.plot(loop.real, -loop.imag, color=COLORS[j], lw=.8, alpha=.3, ls='--')
                ax.plot(loop.real, np.where(mask, -loop.imag, np.nan), color=COLORS[j], lw=.8, alpha=.4)
            else:
                ax.plot(loop.real, loop.imag, color=COLORS[j], lw=1.55, ls='--', label=annotation)
                ax.plot(loop.real, -loop.imag, color=COLORS[j], lw=.8, alpha=.3, ls='--')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), title='Phase / gain margin', title_fontsize=8)
    figure_title(fig, f'{axis.title()} camera-stage frequency response')
    return fig


def plot_describing(yaw):
    fixed = yaw['motor_model']
    params = yaw['selection']['selected']['values']
    width = params.get('width_rad', 0.)
    f = model.GRID
    fig, ax = plt.subplots(figsize=(8.5, 5.25), layout='constrained')
    complex_frame(ax, ((-4.3, 1.05), (-4.2, 1.65)))
    figure_title(fig, 'Yaw describing-function Nyquist comparison')
    ratios = np.geomspace(.501, 60, 450)
    analytical = -1 / model.play_fundamental(ratios, 1.)
    ax.plot(analytical.real, analytical.imag, color=DARK, lw=1.7, label='Analytical −1/N(A), pure play')
    if width:
        labels = (1.5, 3.)
        for r in labels:
            z = -1 / model.play_fundamental(r, 1.)
            ax.plot(z.real, z.imag, color=DARK, marker='.', ms=5)
            ax.annotate(f'A/W {r:g}', (z.real, z.imag), xytext=(-7, -10), textcoords='offset points',
                        ha='right', fontsize=8)
    for j, kp in enumerate(model.GAINS['yaw']):
        linear = study.candidate_response(fixed, f) * model.linear_stage(params, f)
        loop = study.loop_response(linear, f, kp, 70)
        ax.plot(loop.real, loop.imag, lw=1.4, color=COLORS[j], label=f'Linear loop, Kp {kp:g}')
    points = [r for r in yaw['holdout']['yaw-sine-0p25']['sine'] if r['resolved']]
    for i, row in enumerate(points):
        measured = as_complex(row['measured_minus_inverse_play'])
        predicted = as_complex(row['predicted_minus_inverse_play'])
        ax.plot(measured.real, measured.imag, ls='', marker='D', ms=5, mfc='white', mec=COLORS[3],
                label='Held-out measured, linear part removed' if i == 0 else None)
        ax.plot(predicted.real, predicted.imag, ls='', marker='x', ms=5, color=COLORS[3],
                label='Model at measured motor amplitude' if i == 0 else None)
        ax.annotate(f"{row['frequency_hz']:g} Hz", (measured.real, measured.imag),
                    xytext=(8, 4 + (i % 2)*5), textcoords='offset points', fontsize=8, color=COLORS[3])
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    ax.text(.02, .03, '70 ms camera delay\nA ≤ W/2 has no finite −1/N\nSmall-amplitude sines unresolved',
            transform=ax.transAxes, va='bottom', fontsize=8,
            bbox=dict(boxstyle='round,pad=.3', fc='white', ec='#D8DEE3'))
    return fig


def plot_overlays(summary, overlays):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.9), layout='constrained', sharex='col')
    figure_title(fig, 'Independent step-and-settle replay')
    for col, axis in enumerate(('pitch', 'yaw')):
        data = overlays[axis]
        result = summary['axes'][axis]['holdout'][f'{axis}-steps-valid']['time']
        t, angles = data['time'], data['angles']
        motor, motor_model, stage, fit, chain = angles * 1000
        ax_angle, ax_rate = axes[:, col]
        ax_angle.set_title(f'{axis.title()} validation run', loc='left', fontweight='bold')
        for ax, signals, field, unit, factor in (
            (ax_angle, (motor, motor_model, stage, fit, chain), 'angle', 'mrad', 1000),
            (ax_rate, tuple(data[k] for k in ('motor_rate', 'motor_model_rate', 'stage_rate',
                                            'predicted_rate', 'chained_rate')), 'rate', 'rad/s', 1),
        ):
            for lo, hi in data['settle']:
                ax.axvspan(lo, hi, color='#EDF1F4', lw=0)
            ax.grid(True)
            for y, color, ls, lw, label in zip(
                    signals, ('#687682', '#ACB4BA', DARK, COLORS[0], COLORS[1]),
                    ('-', ':', '-', '--', '-.'), (.75, .75, .9, 1.15, .95),
                    ('Motor encoder', 'Motor model', 'Stage IMU', 'Stage from encoder', 'Stage from command')):
                ax.plot(t, y, color=color, ls=ls, lw=lw, label=label)
            entries = []
            for key, label in [('stage', 'Encoder input'), ('chained', 'Command input')]:
                row = result[f'{key}_{field}']
                entries.append(f"{label}   RMSE {factor*row['rmse']:.3g} {unit}   VAF {number(row['vaf_pct'], 1)}%")
            ax.text(.015, .98, '\n'.join(entries), transform=ax.transAxes, va='top', fontsize=7.4,
                    bbox=dict(boxstyle='round,pad=.23', fc='white', ec='#D8DEE3', alpha=.94))
            ax.margins(x=0, y=.25)
        ax_angle.set_ylabel('Re-anchored angle (mrad)')
        ax_rate.set(xlabel='Elapsed time (s)', ylabel='Angular rate (rad/s)')
    handles, _ = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles=handles + [Patch(facecolor='#EDF1F4', label='Settle')],
                      loc='lower left', ncol=3, fontsize=7.3)
    return fig


def figures(output, summary, overlays):
    with plt.rc_context(LAYOUT):
        pitch, yaw = (summary['axes'][axis] for axis in ('pitch', 'yaw'))
        builders = [
            ('pitch_bode_nyquist', lambda: plot_bode_nyquist('pitch', pitch)),
            ('yaw_bode_nyquist', lambda: plot_bode_nyquist('yaw', yaw)),
            ('describing_function_nyquist', lambda: plot_describing(yaw)),
            ('plant_validation_overlays', lambda: plot_overlays(summary, overlays)),
        ]
        for name, build in builders:
            fig = build()
            fig.savefig(output / f'{name}.png', dpi=300)
            fig.savefig(output / f'{name}.pdf')
            plt.close(fig)
