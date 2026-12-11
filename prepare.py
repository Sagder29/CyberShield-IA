"""Prepara una división por host, normalizada solo con entrenamiento."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.features import extract, hostname, NAMES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'


def main():
    source = DATA / 'PhiUSIIL_Phishing_URL_Dataset.csv'
    if not source.exists():
        raise SystemExit(f'Falta el CSV oficial: {source}')
    if (RESULTS / 'final.json').exists() or (RESULTS / 'final_started.flag').exists():
        raise SystemExit('Evaluación final ya iniciada. No regeneres la división para ajustar el modelo.')
    raw = pd.read_csv(source, usecols=['URL', 'label'])
    missing = raw.isna().sum().to_dict()
    df = raw.dropna().copy()
    df = df[df['label'].isin([0, 1])]
    df['URL'] = df['URL'].astype(str).str.strip()
    conflicts = df.groupby('URL')['label'].transform('nunique') > 1
    df = df[~conflicts].drop_duplicates('URL')
    X, y, groups = [], [], []
    invalid = 0
    for url, label in df[['URL', 'label']].itertuples(index=False, name=None):
        try:
            v, host = extract(url), hostname(url)
        except (ValueError, UnicodeError):
            invalid += 1
            continue
        X.append(v); y.append(1-int(label)); groups.append(host)
    X, y, groups = np.array(X), np.array(y), np.array(groups)
    if len(X) < 500:
        raise SystemExit('Se requieren al menos 500 muestras válidas.')
    rng = np.random.default_rng(42)
    hosts = rng.permutation(np.unique(groups))
    a, b = int(.70*len(hosts)), int(.85*len(hosts))
    masks = [np.isin(groups, g) for g in (hosts[:a], hosts[a:b], hosts[b:])]
    if any(len(np.unique(y[m])) != 2 for m in masks):
        raise SystemExit('Una partición no contiene las dos clases. Revisa el diseño.')
    mu, sigma = X[masks[0]].mean(0), X[masks[0]].std(0)
    sigma[sigma == 0] = 1
    for name, mask in zip(('train','val','test'), masks):
        np.savez_compressed(DATA / f'{name}.npz', X=(X[mask]-mu)/sigma, y=y[mask])
    np.savez_compressed(DATA / 'scaler.npz', mu=mu, sigma=sigma)
    tr = pd.DataFrame(X[masks[0]], columns=NAMES)
    tr['phishing'] = y[masks[0]]
    tr.describe().to_csv(RESULTS / 'descriptivos_train.csv')
    tr.corr().to_csv(RESULTS / 'correlaciones_train.csv')
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(tr.corr(), vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(tr.columns)), tr.columns, rotation=75, ha='right')
    ax.set_yticks(range(len(tr.columns)), tr.columns)
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(RESULTS/'correlaciones.png', dpi=140); plt.close(fig)
    tr[NAMES].hist(figsize=(12,9), bins=30); plt.tight_layout(); plt.savefig(RESULTS/'distribuciones.png', dpi=140); plt.close('all')
    fig, ax = plt.subplots(); ax.bar(['Legítimo','Phishing'], np.bincount(y[masks[0]], minlength=2)); ax.set_ylabel('Registros'); fig.savefig(RESULTS/'balance.png', dpi=140); plt.close(fig)
    info = {'original':len(raw), 'validas':len(X), 'faltantes':missing, 'filas_conflictivas':int(conflicts.sum()), 'urls_invalidas':invalid, 'variables':NAMES, 'semilla':42, 'particiones':{n:int(m.sum()) for n,m in zip(('train','val','test'), masks)}, 'clases_train':np.bincount(y[masks[0]], minlength=2).tolist(), 'hosts_sin_solapamiento':True}
    (RESULTS/'datos.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(info, indent=2, ensure_ascii=False))

if __name__ == '__main__': main()
