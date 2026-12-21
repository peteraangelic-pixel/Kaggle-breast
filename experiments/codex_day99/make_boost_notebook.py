"""Generate offline v3 submission notebook from the verified v2 and boosting code."""
import json
from pathlib import Path
here=Path(__file__).parent
nb=json.loads((here/"day99_rank.ipynb").read_text())
src=(here/"boost_search.py").read_text()
# Extract exactly the chosen inference path (no additive variants or CV).
ranker=src[src.index("def rank_predict"):src.index("def additive")]
variants=src[src.index("def variants"):src.index("def init")]
variants=variants.replace("def variants(train,valid,t,e,groups,backend=None,quick=False):","def variants(train,valid,t,e,groups):")
variants=variants.replace("    ph=m.Cox(t,e)\n","").replace("        x,z=m.transform(a,b)","        x,z=transform(a,b)")
a=variants.index("        ax,az=additive(a,b)")
b=variants.index("        # Native C++",a)
variants=variants[:a]+variants[b:]
variants=variants.replace('    result["additive_family"]=mix([k for k in result if "_add" in k])\n','')
variants=variants.replace('    result["v2_add"]=mix(["v2","additive_family"])\n','')
variants=variants.replace('    result["v2_all"]=mix(["v2","v2","additive_family","boost_family"])\n','')
# Standard notebook source and frozen inference function. Keep v2 function intact.
final_cell=nb["cells"][-1]
final_src="".join(final_cell["source"])
assert "submit_final(locate())" in final_src
final_src=final_src.replace("with threadpool_limits(limits=1):\n    submit_final(locate())\n","")
submission='''def submit_boost(root,output=Path("submission.csv")):
    train,x,k=load_features(root,"train")
    test,z,j=load_features(root,"test")
    if k!=j or not x.columns.equals(z.columns):
        raise ValueError("Check train/test schemas")
    t,e=train.PROGRESSDAY.to_numpy(float),train.PROGRESS.to_numpy(float)
    if not (np.isfinite(t).all() and (t>99).all() and np.isin(e,[0,1]).all()):
        raise ValueError("Invalid training labels")
    preds=variants(panels(train,x,k),panels(test,z,j),t,e,test.STUDYTYPE.to_numpy())
    risk=preds["v2_boost"]
    sub=pd.DataFrame({ID:test.index,"prediction":risk})
    sample=pd.read_csv(root/"sample_submission.csv",dtype={ID:"string"})
    if (list(sample.columns)!=list(sub.columns) or not np.isfinite(risk).all()
        or len(sample)!=len(test) or set(sample[ID])!=set(test.index)):
        raise ValueError("Invalid submission")
    sub.to_csv(output,index=False,encoding="utf-8")
    print("Patients:",len(train),"Saved",output,"rows:",len(sub))

with threadpool_limits(limits=1):
    submit_boost(locate())
'''
nb["cells"][-2]["source"]=["## 5. Survival boosting and inference\n","Three independent families of Cox/AFT/CatBoost models are ranked within study. Their mean ranking is blended 50/50 with the earlier ensemble. No external data or weights.\n"]
final_cell["source"]=(final_src+"\n"+ranker+"\n"+variants+"\n"+submission).splitlines(True)
for cell in nb["cells"]:
    if cell["cell_type"]=="code":
        compile("".join(cell["source"]),"generated_boost_notebook","exec")
        cell["outputs"]=[]
        cell["execution_count"]=None
(here/"day99_boost.ipynb").write_text(json.dumps(nb,indent=1)+"\n")
