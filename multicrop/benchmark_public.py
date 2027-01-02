"""Bounded opt-in public dataset sample; real photos only; no scraping credentials.
Dataset: Project-AgML/fresh_rotten_fruit_classification (CC BY 4.0).
Physical specimen IDs are absent: exact and perceptual duplicates are removed;
it is an exploratory sample, not independent farm validation. Models never ship.
"""
import csv,json,tempfile,time,hashlib
from pathlib import Path
from urllib.parse import urlencode,urlparse
from urllib.request import urlopen,Request
from .quality import decode,features,fingerprint
from .train_quality import train
DATASET="Project-AgML/fresh_rotten_fruit_classification"

def get(url,limit):
    if urlparse(url).scheme!="https": raise ValueError("HTTPS required")
    with urlopen(Request(url,headers={"User-Agent":"HarvestSlot-research/1.0"}),timeout=12) as response:
        data=response.read(limit+1)
        if len(data)>limit: raise ValueError("response too large")
        return data

def run(root):
    entries=[]; counts={}; seen=set(); started=time.monotonic()
    for offset in range(0,3200,100):
        if time.monotonic()-started>125: break
        params=urlencode(dict(dataset=DATASET,config="raw",split="train",offset=offset,length=100))
        page=json.loads(get("https://datasets-server.huggingface.co/rows?"+params,8_000_000))
        field={f["name"]:f["type"] for f in page["features"]}
        def resolve(key,value):
            if isinstance(value,int) and field[key].get("_type")=="ClassLabel": return field[key]["names"][value]
            return str(value)
        for item in page["rows"]:
            row=item["row"]
            crop=resolve("fruit_type",row["fruit_type"]).lower().strip().rstrip("s")
            label=resolve("label",row["label"]).lower().strip()
            if crop not in ("apple","grape") or label not in ("fresh","rotten"): continue
            key=crop,label
            if counts.get(key,0)>=25: continue
            if time.monotonic()-started>125: break
            try:
                data=get(row["image"]["src"],5_000_000); img=decode(data); features(img)
                fp=fingerprint(img); digest=hashlib.sha256(data).hexdigest()
                if (crop,fp) in seen or digest in seen: continue
                seen.add((crop,fp)); seen.add(digest)
                name=f"{item['row_idx']}.img"; (root/name).write_bytes(data)
                entries.append([crop,"normal_appearance" if label=="fresh" else "defect_suspected",fp,name])
                counts[key]=counts.get(key,0)+1
            except (OSError,ValueError,KeyError): continue
        if not page["rows"] or all(counts.get((c,l),0)>=25 for c in ("apple","grape") for l in ("fresh","rotten")): break
    with (root/"manifest.csv").open("w") as f:
        writer=csv.writer(f);writer.writerow(["crop","label","group_id","path"]);writer.writerows(entries)
    results=train(root/"manifest.csv",root/"models","real_labeled_images")
    return {"status":"sampled_not_field_validated","dataset":DATASET,"counts":{"/".join(k):v for k,v in counts.items()},"metrics":results}

if __name__=="__main__":
    try:
        with tempfile.TemporaryDirectory() as temp: result=run(Path(temp))
    except Exception as exc:
        result={"status":"unavailable","dataset":DATASET,"error":str(exc)[:200]}
    print("PUBLIC_IMAGE_EXPERIMENT "+json.dumps(result,ensure_ascii=False))
