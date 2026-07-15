import sys, os, csv, time, warnings
sys.path.insert(0, '.')
warnings.filterwarnings('ignore')
import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from pcnet import PCNet
from pcnet_data import load_all_turns, slice_causal

PC_FEATURE_NAMES = ['pc_e0_mean', 'pc_e0_last', 'pc_e0_pw_mean', 'pc_e0_pw_last', 'pc_e0_trend', 'pc_h1_norm']


def diag_to_vec(diag):
    return [diag['e0_mean'], diag['e0_last'], diag['e0_precisionw_mean'],
            diag['e0_precisionw_last'], diag['e0_trend'], diag['h1_norm_last']]


def train_pcnet(turn_ids, all_turns, epochs=1, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    net = PCNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        order = list(turn_ids)
        np.random.RandomState(seed + ep).shuffle(order)
        for tid in order:
            feats, _ = all_turns[tid]
            if feats.shape[0] < 20:
                continue
            opt.zero_grad()
            loss, _ = net.forward_sequence(feats, train_mode=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
    net.eval()
    return net


def run(data_dir, n_splits=3, epochs=1, seed=0):
    rows = list(csv.DictReader(open(os.path.join(data_dir, 'labels.csv'))))
    turn_ids_all = sorted({r['turn_id'] for r in rows})
    all_turns = load_all_turns(data_dir)

    groups = np.array([r['turn_id'] for r in rows])
    gkf = GroupKFold(n_splits=n_splits)
    dummy_X = np.zeros((len(rows), 1))

    pc_feats_by_key = {}

    fold = 0
    for tr_idx, te_idx in gkf.split(dummy_X, groups=groups):
        fold += 1
        tr_turn_ids = sorted({groups[i] for i in tr_idx})
        te_rows = [rows[i] for i in te_idx]
        t0 = time.time()
        net = train_pcnet(tr_turn_ids, all_turns, epochs=epochs, seed=seed + fold)
        print(f'  fold {fold}: trained on {len(tr_turn_ids)} turns in {time.time()-t0:.1f}s, '
              f'extracting features for {len(te_rows)} held-out pauses')
        for r in te_rows:
            tid = r['turn_id']
            feats, ftimes = all_turns[tid]
            seg = slice_causal(feats, ftimes, float(r['pause_start']))
            if seg.shape[0] < 20:
                diag = {'e0_mean': 0.0, 'e0_last': 0.0, 'e0_precisionw_mean': 0.0,
                        'e0_precisionw_last': 0.0, 'e0_trend': 0.0, 'h1_norm_last': 0.0}
            else:
                diag = net.encode_causal(seg)
            pc_feats_by_key[(tid, r['pause_index'])] = diag_to_vec(diag)

    return pc_feats_by_key


if __name__ == '__main__':
    import pickle
    for lang in ['english', 'hindi']:
        print(f'=== {lang} ===')
        pc = run(f'../eot_handout/eot_data/eot_data/{lang}', n_splits=3, epochs=1)
        with open(f'pc_feats_{lang}.pkl', 'wb') as f:
            pickle.dump(pc, f)
        print(f'saved pc_feats_{lang}.pkl ({len(pc)} pauses)')
