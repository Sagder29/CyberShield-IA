"""Experimentos de validación y evaluación final separada."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import model
from src.features import NAMES

R=Path('results'); D=Path('data')
CONFIGS=[('referencia', .1, 200, 1., 9), ('tasa menor', .01, 200, 1., 9), ('mas epocas', .1, 400, 1., 9), ('menos datos', .1, 200, .5, 9)]

def load(name):
    with np.load(D/f'{name}.npz') as f: return f['X'], f['y']

def metrics(y, p):
    vp = int(np.sum((y == 1) & (p == 1)))
    vn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))

    return {
        'exactitud': float(np.mean(y == p)),
        'precision': vp / (vp + fp) if vp + fp else 0.0,
        'sensibilidad': vp / (vp + fn) if vp + fn else 0.0,
        'f1': float(model.f1_score_own(y, p)),
        'matriz': [[vn, fp], [fn, vp]]
    }

def fit(cfg,X,y):
    name,lr,epochs,fraction,nfeatures=cfg
    ids=np.random.default_rng(42).permutation(len(y))[:int(len(y)*fraction)]
    t=time.perf_counter(); w,b,h=model.train(X[ids,:nfeatures],y[ids],lr=lr,epochs=epochs)
    return w,b,h,time.perf_counter()-t

def validate():
    if (R/'final_started.flag').exists(): raise SystemExit('La prueba final ya fue iniciada. No ajustes el modelo con esos resultados.')
    X,y=load('train'); V,v=load('val')
    rows=[]; fig,ax=plt.subplots()
    for cfg in CONFIGS:
        w,b,h,seconds=fit(cfg,X,y)
        m=metrics(v,model.predict(V[:,:cfg[4]],w,b)); tr=metrics(y,model.predict(X[:,:cfg[4]],w,b))
        rows.append({'config':cfg[0],'lr':cfg[1],'epochs':cfg[2],'fraction':cfg[3],'f1_train':tr['f1'],'segundos':seconds,**m})
        ax.plot(h,label=cfg[0]); print(rows[-1])
    ax.set(xlabel='Época',ylabel='Costo'); ax.legend(); fig.tight_layout(); fig.savefig(R/'costos.png'); plt.close(fig)
    table=pd.DataFrame(rows); table.to_csv(R/'experimentos.csv',index=False)
    ax=table.plot.bar(x='config',y=['f1_train','f1'],ylim=(0,1),rot=15); ax.set_ylabel('F1'); ax.figure.tight_layout(); ax.figure.savefig(R/'experimentos.png'); plt.close(ax.figure)
    majority=int(np.bincount(y).argmax()); base=metrics(v,np.full_like(v,majority))
    best=max(range(len(rows)),key=lambda i:rows[i]['f1'])
    (R/'seleccion.json').write_text(json.dumps({'indice':best,'config':CONFIGS[best],'baseline_validacion':base},indent=2),encoding='utf-8')
    print('Baseline validación:',base,'Seleccionado:',CONFIGS[best])

def final():
    if (R/'final_started.flag').exists(): raise SystemExit('Prueba final ya iniciada; no repetir para optimizar.')
    selection=json.loads((R/'seleccion.json').read_text(encoding='utf-8')); cfg=CONFIGS[selection['indice']]
    X,y=load('train')
    w,b,h,seconds=fit(cfg,X,y)
    from scipy.optimize import minimize

    ids = np.random.default_rng(42).permutation(len(y))
    ids = ids[:int(len(y) * cfg[3])]

    A = np.column_stack((
        X[ids, :cfg[4]],
        np.ones(len(ids))
    ))

    labels = y[ids]

    def objective(theta):
        z = A @ theta
        return float(np.mean(
            np.logaddexp(0, z) - labels * z
        ))

    t = time.perf_counter()

    ref = minimize(
        objective,
        np.zeros(A.shape[1]),
        method="L-BFGS-B",
        options={"maxiter": 1000}
    )

    ref_seconds = time.perf_counter() - t

    if not ref.success:
        raise RuntimeError(ref.message)
    (R/'final_started.flag').write_text('Prueba reservada: no ajustar a partir de los resultados.\n',encoding='utf-8')
    T,test=load('test'); T=T[:,:cfg[4]]; pred=model.predict(T,w,b)
    majority=int(np.bincount(y).argmax())
    out = {
        'config': cfg,
        'propio': metrics(test, pred),
        'baseline': metrics(
            test, np.full_like(test, majority)
        ),
        'scipy': metrics(
            test,
            (T @ ref.x[:-1] + ref.x[-1] >= 0).astype(int)
        ),
        'segundos_propio': seconds,
        'segundos_scipy': ref_seconds
    }
    (R/'final.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    with np.load(D/'scaler.npz') as s: np.savez(R/'modelo.npz',w=w,b=b,mu=s['mu'],sigma=s['sigma'])
    errors=np.flatnonzero(test!=pred)[:10]
    pd.DataFrame(T[errors],columns=NAMES[:cfg[4]]).assign(real=test[errors],predicho=pred[errors]).to_csv(R/'errores_normalizados.csv',index=False)
    fig,ax=plt.subplots(); matrix=np.array(out['propio']['matriz']); ax.imshow(matrix,cmap='Blues')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(matrix[i,j]),ha='center',va='center')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Legítimo','Phishing'],yticklabels=['Legítimo','Phishing'],xlabel='Predicción',ylabel='Real'); fig.tight_layout(); fig.savefig(R/'matriz.png'); plt.close(fig)
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['validacion','final']); a=p.parse_args(); validate() if a.phase=='validacion' else final()
