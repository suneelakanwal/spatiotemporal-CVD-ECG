"""Do the tests notice real mistakes? Plants one bug at a time in a copy of the code; a named test must fail.

    python scripts/check_tests_catch_leaks.py /tmp/planted
"""
import shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R=Path(__file__).resolve().parents[1];W=Path(sys.argv[1]).resolve();T='cvd/training/framingham.py';G='cvd/graphs/knn.py';D='cvd/data/framingham.py';M='cvd/models/framingham.py';E='cvd/evaluation/framingham.py';O='cvd/data/outcome.py';P='cvd/protocol.py'
B=[
("preprocessing fitted on inner-validation rows too",T,"fit(X_fit)\n    space","fit(pd.concat([X_fit, *held]))\n    space","receive_fitting"),
("training includes the inner-validation rows",T,"X_train.iloc[tr], y_train[tr], [X_train.iloc[va]], s)","X_train, y_train, [X_train.iloc[va]], s)","never_reach"),
("final refit uses the test rows",T,"prepare(cfg, name, hp, X.iloc[train], y[train], [], s)","prepare(cfg, name, hp, X, y, [], s)","final_refit"),
("threshold recomputed on the test fold",T,"for t, v in sel[\"thresholds\"].items():\n        pred","for t, v in choose_thresholds(y[test], prob, ev).items():\n        pred","thresholds_and_calibration"),
("held-out patients act as neighbours",G,"nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(S_train)","nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(np.vstack([S_train, S_held]))","neighbours_are or held_out"),
("GAT output is discarded before the classifier",M,"        both = torch.cat([g, x], 1)\n","        g = g.detach() * 0\n        both = torch.cat([g, x], 1)\n","reaches or gradients or planted"),
("protocol lock is ignored",T,"frozen = protocol.require_frozen(cfg, lock)","frozen = {}","locked"),
("changed selection accepted after freezing",T,"if json.loads(manifest.read_text()).get(key) != hashlib.sha256(raw).hexdigest():","if False:","locked"),
("bootstrap treats repeats as different patients",E,"w = d.y_true.to_numpy(), d.score.to_numpy(), W[:, d.row_id.to_numpy()]","w = d.y_true.to_numpy(), d.score.to_numpy(), np.random.default_rng(len(out)).permuted(W, axis=1)[:, d.row_id.to_numpy()]","shrink"),
("SMOTE invents category values",D,"SMOTENC(categorical_features=discrete, random_state=seed)","__import__('imblearn.over_sampling', fromlist=['SMOTE']).SMOTE(random_state=seed)","smote"),
("the original fault: TIMECHD alone counts as CHD",O,"return (chd & early).to_numpy(int), status","return early.to_numpy(int), status","outcome_needs"),
("CHD after ten years counts as an event",O,"return (chd & early).to_numpy(int), status","return chd.to_numpy(int), status","outcome_needs"),
("patients with CHD at baseline are kept",O,"(source.PERIOD == 1) & (source.PREVCHD == 0)","(source.PERIOD == 1)","eligib"),
("later examinations count as extra patients",O,"(source.PERIOD == 1) & (source.PREVCHD == 0)","(source.PREVCHD == 0)","eligib"),
("the original label is given to the models",D,"return df[cols].astype(float), df[target]","return df[cols + [ds['original_label']]].astype(float), df[target]","only_the_15 or never_reach"),
("outcome columns accepted as predictors",D,"if set(cols) & (outcome.AFTER_BASELINE | {target}):","if False:","known_after_baseline"),
("undocumented label differences accepted",O,"if not np.array_equal(original == 1, np.isin(status, (CHD, *FALSE_POSITIVE))):","if False:","undocumented"),
("the superseded label can be approved",P,"if cfg[\"dataset\"][\"target\"] == ORIGINAL:","if False:","superseded"),
("sensitivity analysis drops the wrong patients",E,"use = ~d.status.isin(drop).to_numpy()","use = d.status.isin(drop).to_numpy()","sensitivity_analyses"),
]
def go(i):
    n,f,a,b,k=B[i];d=W/str(i)
    for x in('cvd','tests','configs','scripts'): shutil.copytree(R/x,d/x)
    s=(d/f).read_text();assert s.count(a)==1,(n,s.count(a));(d/f).write_text(s.replace(a,b))
    o=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','-W','ignore','tests','-k',k,'--basetemp',str(W/f't{i}')],cwd=d,capture_output=True,text=True).stdout
    fail=[l.split('::')[1].split(' - ')[0] for l in o.splitlines() if l.startswith('FAILED')]
    return n,fail or 'NOT DETECTED '+o[-300:]
if W.exists(): sys.exit(f'{W} exists; give a new folder')
for r in ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 4).map(go,range(len(B))):print(r)
