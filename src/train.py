"""Two-stage training of LSTM-SC exactly as in the authors' notebooks:
stage 1: Adam lr 1e-3, batch 32, MAE loss (+ L2 5e-4 on conv kernels), keep best val-loss checkpoint;
stage 2: reload best, lr 1e-4, batch 256, keep best val-loss checkpoint.
Max 30 epochs per stage (as in the notebooks); we add early stopping (patience 6) to save compute.
"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from model import LSTMSC
from data import windows, inverse, metrics

def run(Xtr, ytr, Xva, yva, Xte, yte, lo, hi, seed, use_sc=True, horizon=24, out=None,
        stages=((1e-3, 32, 30), (1e-4, 256, 30)), patience=6, l2=5e-4, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    F = Xtr.shape[2]
    m = LSTMSC(F, horizon=horizon, use_sc=use_sc)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)

    def predict(X):
        m.eval(); outp = []
        with torch.no_grad():
            for i in range(0, len(X), 4096): outp.append(m(torch.from_numpy(X[i:i+4096])).numpy())
        return np.concatenate(outp)

    def val_loss():
        p = predict(Xva); return float(np.mean(np.abs(p - yva)))

    best, best_state, hist = 1e9, None, []
    t0 = time.time()
    for si, (lr, bs, max_ep) in enumerate(stages):
        if best_state is not None: m.load_state_dict(best_state)
        opt = torch.optim.Adam(m.parameters(), lr=lr, eps=1e-7)
        bad = 0
        for ep in range(max_ep):
            m.train(); perm = torch.randperm(len(Xtr_t)); tot = 0.0; nb = 0
            for i in range(0, len(perm), bs):
                idx = perm[i:i+bs]
                p = m(Xtr_t[idx]); loss = (p - ytr_t[idx]).abs().mean()
                if use_sc and l2: loss = loss + l2 * m.l2_penalty()
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
            vl = val_loss(); hist.append(dict(stage=si+1, epoch=ep+1, train=tot/nb, val=vl))
            improved = vl < best
            if improved: best, bad = vl, 0; best_state = {k: v.clone() for k, v in m.state_dict().items()}
            else: bad += 1
            log(f'seed {seed} stage {si+1} ep {ep+1} train {tot/nb:.5f} val {vl:.5f} {"*" if improved else ""} ({time.time()-t0:.0f}s)')
            if bad >= patience: break
    m.load_state_dict(best_state)
    yp = inverse(predict(Xte), lo, hi); yt = inverse(yte, lo, hi)
    res = metrics(yt, yp); res.update(seed=seed, best_val=best, minutes=(time.time()-t0)/60,
                                      epochs=len(hist), params=sum(p.numel() for p in m.parameters()))
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(dict(result=res, history=hist), open(out + '.json', 'w'), indent=1)
        np.save(out + '_pred.npy', yp.astype(np.float32))
        torch.save(m.state_dict(), out + '_model.pt')
    return res
