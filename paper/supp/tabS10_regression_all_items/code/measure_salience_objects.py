"""Bottom-up salience of the NEW object items (mug/plant/phone x ctrl/matched/gray/scrambled + noise_square), with exactly the
measures of measure_salience.py (per_image is imported unchanged; same empty background gwi_apple_ctrl/empty, same item boxes).
Object names: mug, mug_matched, mug_gray, mug_scrambled, ... , noise_square. Writes results_v6/salience_objects/salience.csv
(append to results_v5/salience/salience.csv for the regression)."""
import os, pandas as pd
from multiprocessing import Pool
from measure_salience import per_image
OUT = 'results_v6/salience_objects'; os.makedirs(OUT, exist_ok=True)

def items():
    rows = []
    sets = [(o if v == 'ctrl' else f'{o}_{v}', f'gwi_{o}_{v}') for o in ('mug', 'plant', 'phone') for v in ('ctrl', 'matched', 'gray', 'scrambled')]
    for obj, folder in sets + [('noise_square', 'gwi_noise_square')]:
        for r in pd.read_csv(f'{folder}/positions.csv').itertuples():
            st = r.cond.split('_')[0]; st = 'grad' if st == 'g' else st; src = r.cond.split('_', 1)[1]
            rows.append((obj, st, src, f'{folder}/{r.cond}/{r.image}', r.image, r.obj_x1, r.obj_y1, r.obj_x2, r.obj_y2))
    return pd.DataFrame(rows, columns=['object', 'set', 'src_cond', 'path', 'image', 'x1', 'y1', 'x2', 'y2'])

if __name__ == '__main__':
    if os.path.exists(f'{OUT}/salience.csv'): raise SystemExit('exists; refusing to overwrite')
    I = items(); print('items to measure:', len(I), I.groupby('object').size().to_dict(), flush=True)
    with Pool(8) as p: res = p.map(per_image, list(I.groupby('image')), chunksize=1)
    S = pd.DataFrame([o for r in res for o in r]); S.to_csv(f'{OUT}/salience.csv', index=False)
    print(S.groupby('object')[['sal_rel', 'dE_ring', 'dL_ring', 'L_std', 'area_px']].median().round(2).to_string())
    print('items with too few changed pixels (no measure):', int(S.sal_rel.isna().sum()))
