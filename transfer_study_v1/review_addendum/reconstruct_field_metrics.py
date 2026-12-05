from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'transfer_study_v1'
MRI = STUDY / 'mri_adaptation_v1'
EXTERNAL = ROOT / 'external_replication_v1'

def read(path):
    return json.loads(path.read_text())

def load_bases():
    original = read(EXTERNAL / 'protocol.json')['candidate_names']
    protocol = read(STUDY / 'data/protocol_v2.json')
    g, weight = protocol['g'], protocol['lambda']
    manifest = read(EXTERNAL / 'qa_exclude_fz_v2/coefficient_manifest.json')
    bases = {}
    with np.load(MRI / 'data/coefficients.npz') as bank:
        names = bank['candidate_names'].tolist()
        assert names[0] == original[0] == 'Cz'
        keep = [original[1:].index(name) for name in names[1:]]
        models = bank['subject_ids'].tolist()
        targets = bank['target_names'].tolist()
        for evidence in manifest['evidence']:
            subject = evidence['subject']
            source = Path(evidence['field_QA_path'])
            if not source.is_file():
                relative = str(source).split('/external_replication_v1/', 1)[1]
                source = EXTERNAL / relative
            raw = source.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == evidence['field_QA_sha256']
            for data in json.loads(raw)['targets']:
                target = data['target']
                q_target = np.asarray(data['Q_normal'])[np.ix_(keep, keep)]
                q_off = np.asarray(data['Q_off'])[np.ix_(keep, keep)]
                mean_target = np.asarray(data['mean_normal_basis'])[keep]
                idx = (models.index(subject), targets.index(target))
                np.testing.assert_allclose((q_target + weight*q_off)/g**2, bank['q'][idx], rtol=0, atol=1e-12)
                np.testing.assert_allclose(mean_target/g, bank['r'][idx], rtol=0, atol=1e-12)
                bases[subject, target] = q_target, q_off, mean_target
    assert len(bases) == 76
    return bases, names, g, weight

def main():
    bases, names, g, weight = load_bases()
    with (MRI / 'results/evaluations.csv').open() as source:
        scores = {
            (row['case_id'], row['subject']): row for row in csv.DictReader(source)
            if float(row['step_mA']) == 0.01
        }
    rows = []
    max_error = 0.0
    for cmd in read(MRI / 'results/current_commands.json'):
        if cmd['step_mA'] != 0.01:
            continue
        case, subject, target = cmd['case_id'], cmd['subject'], cmd['target']
        assert cmd['candidate_names'] == names
        q_target, q_off, mean_target = bases[subject, target]
        score = scores[case, subject]
        amplitude_selected = float(score['amplitude_loss']) < float(score['baseline_loss'])
        stages = [
            ('baseline', 'baseline_units', 'baseline_loss'),
            ('amplitude_with_fallback', 'amplitude_units', 'amplitude_loss') if amplitude_selected
            else ('amplitude_with_fallback', 'baseline_units', 'baseline_loss'),
            ('adapted', 'adapted_units', 'adapted_loss'),
            ('fixed_layout_continuous', 'continuous_mA', 'fixed_continuous_loss'),
        ]
        for label, field, loss_key in stages:
            current = np.asarray(cmd[field][1:]) * (0.01 if field.endswith('_units') else 1.0)
            target_mean = mean_target @ current
            target_error_sq = float(current @ q_target @ current - 2*g*target_mean + g*g)
            off_sq = float(current @ q_off @ current)
            assert min(target_error_sq, off_sq) >= 0
            loss = (target_error_sq + weight*off_sq) / g**2
            error = abs(loss - float(score[loss_key]))
            assert error < 1e-10
            max_error = max(max_error, error)
            rows.append(dict(
                case_id=case, subject=subject, target=target, K=cmd['K'], stage=label,
                target_mean_normal_mV_per_m=1000*target_mean,
                target_directional_rmse_mV_per_m=1000*np.sqrt(target_error_sq),
                off_target_field_rms_mV_per_m=1000*np.sqrt(off_sq),
                composite_loss=loss,
            ))
    assert len(rows) == 4*len(scores) == 6400
    assert len({(r['case_id'], r['subject'], r['stage']) for r in rows}) == len(rows)
    output = Path(__file__).with_name('mri_0p01mA_field_metrics.csv')
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print('Max objective reconstruction error:', max_error)
    keys = list(rows[0])[5:]
    for stage, _, _ in stages:
        by_stage = [r for r in rows if r['stage'] == stage]
        print(stage, {k: float(np.mean([row[k] for row in by_stage])) for k in keys})
    lookup = {(row['case_id'], row['subject'], row['stage']): row for row in rows}
    for key in keys:
        differences = np.array([
            lookup[case, subject, 'adapted'][key] - lookup[case, subject, 'baseline'][key]
            for case, subject in scores
        ])
        print(key, 'mean paired change:', differences.mean(), 'lower/unchanged/higher:',
              sum(differences < -1e-8), sum(abs(differences) <= 1e-8), sum(differences > 1e-8))

if __name__ == '__main__':
    main()
