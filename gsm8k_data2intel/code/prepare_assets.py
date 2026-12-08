import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode, urlparse

from common import ROOT, add_decision, model_path, write_json


IDS={"teacher":"Qwen/Qwen2.5-7B-Instruct","0.5B":"Qwen/Qwen2.5-0.5B","1.5B":"Qwen/Qwen2.5-1.5B"}
MIRROR="https://hf-mirror.com"
MODELSCOPE="https://modelscope.cn"
CURL=["curl","--noproxy","*","--proto","=https","--proto-redir","=https","--connect-timeout","15","--fail","--silent","--show-error","--location"]


def metadata(url):
    response=subprocess.run(CURL+["--max-time","70",url],check=True,capture_output=True)
    return json.loads(response.stdout)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def download(urls, output, size, sha):
    if output.is_file() and output.stat().st_size==size and (not sha or checksum(output)==sha):
        return "verified_existing"
    partial=output.with_suffix(output.suffix+".partial")
    for url in urls:
        for attempt in range(2):
            if partial.exists() and partial.stat().st_size>=size:
                if partial.stat().st_size==size and (not sha or checksum(partial)==sha):
                    partial.replace(output)
                    return url
                partial.unlink()
            result=subprocess.run(CURL+["--retry","2","--retry-delay","3","--speed-time","90","--speed-limit","4096",
                                       "--max-time","5400","--continue-at","-","--output",str(partial),url])
            if result.returncode==33:
                partial.unlink(missing_ok=True)
                continue
            if result.returncode==0 and partial.stat().st_size==size and (not sha or checksum(partial)==sha):
                partial.replace(output)
                return url
            if result.returncode==0:
                partial.unlink(missing_ok=True)
    raise RuntimeError(f"verified download failed for {output.name}")


def ranged_model(urls,output,size,sha):
    if output.exists() and output.stat().st_size==size and checksum(output)==sha:
        return "verified_existing"
    chunks=output.with_suffix(output.suffix+".ranges")
    chunks.mkdir(exist_ok=True)
    base=output.with_suffix(output.suffix+".partial")
    start_record=chunks/"prefix.json"
    if start_record.exists():
        offset=json.loads(start_record.read_text())["bytes"]
    else:
        offset=base.stat().st_size if base.exists() else 0
        write_json(start_record,{"bytes":offset})
    if offset>size or (offset and (not base.exists() or base.stat().st_size<offset)):
        raise RuntimeError(f"Incomplete saved prefix for {output.name}")
    part_bytes=32*1024*1024
    intervals=[(start,min(start+part_bytes,size)-1) for start in range(offset,size,part_bytes)]
    scope=next((u for u in urls if u.startswith(MODELSCOPE+"/") and "Revision=master" in u),None)
    alternatives=[scope] if scope else list(urls)
    if scope:
        parts=urlparse(scope)
        repo=parts.path.split("/models/",1)[1].split("/repo",1)[0]
        resolved=f"{MODELSCOPE}/models/{repo}/resolve/master/{output.name}"
        alternatives.extend([resolved,*[url for url in urls if url.startswith(MIRROR+"/")]])
    alternatives=list(dict.fromkeys(alternatives))

    def fetch_chunk(interval):
        start,last=interval
        chunk=chunks/f"{start:016d}.part"
        needed=last-start+1
        if chunk.exists() and chunk.stat().st_size==needed:
            return chunk
        temp=chunk.with_suffix(".partial")
        failures=0
        while failures<20:
            if temp.exists() and temp.stat().st_size>needed:
                temp.unlink()
            already=temp.stat().st_size if temp.exists() else 0
            if already==needed:
                temp.replace(chunk)
                return chunk
            span=min(8*1024*1024,needed-already)
            requested_end=start+already+span-1
            url=alternatives[(failures//3)%len(alternatives)]
            headers=Path(str(chunk)+".headers")
            headers.unlink(missing_ok=True)
            command=CURL+["--http1.1","--max-time","85","--speed-time","20","--speed-limit","16384",
                         "--range",f"{start+already}-{requested_end}","--max-filesize",str(span),
                         "--dump-header",str(headers),"--output","-",url]
            with temp.open("ab" if already else "wb") as stream:
                subprocess.run(command,stdout=stream,stderr=subprocess.DEVNULL)
            values=headers.read_text(errors="replace").splitlines() if headers.is_file() else []
            range_header=next((h.lower() for h in reversed(values) if h.lower().startswith("content-range:")), "")
            if f"bytes {start+already}-{requested_end}/{size}" not in range_header or temp.stat().st_size>already+span:
                with temp.open("r+b") as stream:
                    stream.truncate(already)
            if temp.stat().st_size>already:
                failures=0
            else:
                failures+=1
            headers.unlink(missing_ok=True)
        raise RuntimeError(f"range {start}-{last} incomplete for {output.name}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        jobs=[executor.submit(fetch_chunk,interval) for interval in intervals]
        assembled=[job.result() for job in jobs]
    merged=output.with_suffix(output.suffix+".assembled")
    digest=hashlib.sha256()
    with merged.open("wb") as stream:
        def append(path,remaining):
            with path.open("rb") as source:
                while remaining:
                    data=source.read(min(remaining,8*1024*1024))
                    if not data:
                        raise IOError(f"unexpected EOF in {path}")
                    digest.update(data)
                    stream.write(data)
                    remaining-=len(data)
        if offset:
            append(base,offset)
        for part,part_range in zip(assembled,intervals,strict=True):
            append(part,part_range[1]-part_range[0]+1)
    if merged.stat().st_size!=size or digest.hexdigest()!=sha:
        raise RuntimeError(f"assembled SHA-256 failed for {output.name}")
    merged.replace(output)
    base.unlink(missing_ok=True)
    for part in assembled:
        part.unlink()
    start_record.unlink()
    chunks.rmdir()
    return scope or alternatives[0]


def prepare(model):
    repo=IDS[model]
    destination=Path(model_path(model))
    destination.mkdir(parents=True,exist_ok=True)
    manifest=destination/"DOWNLOAD.json"
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if all((destination/f["name"]).is_file() and (destination/f["name"]).stat().st_size==f["size"] and
               checksum(destination/f["name"])==f["sha256"] for f in old["files"]):
            return
    try:
        hf=metadata(f"{MIRROR}/api/models/{repo}?blobs=true")
    except (subprocess.CalledProcessError,ValueError) as exc:
        hf={}
        print(f"{repo} HF mirror metadata unavailable, using official publisher ModelScope checksum: {exc}",flush=True)
    try:
        ms=metadata(f"{MODELSCOPE}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true")
        ms_files={f["Path"]:f for f in ms["Data"]["Files"] if f["Type"]=="blob"}
    except (subprocess.CalledProcessError,ValueError,KeyError):
        ms_files={}
    hf_files={f["rfilename"]:f for f in hf.get("siblings",[])}
    include={"config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
             "special_tokens_map.json","merges.txt","vocab.json","model.safetensors.index.json","chat_template.jinja","LICENSE"}
    names=sorted(set(hf_files)|set(ms_files))
    selected=sorted((n for n in names if n in include or n.startswith("model") and n.endswith(".safetensors") and "/" not in n),key=lambda name:(name.endswith(".safetensors"),name))
    assert "config.json" in selected and "tokenizer_config.json" in selected
    assert any(n.endswith(".safetensors") for n in selected)
    print(f"{repo}: {len(selected)} files; HF mirror revision {hf.get('sha')}",flush=True)

    def fetch(name):
        h,m=hf_files.get(name,{}),ms_files.get(name,{})
        lfs=h.get("lfs") or {}
        sha=lfs.get("sha256") or lfs.get("oid")
        size=lfs.get("size") or h.get("size") or m.get("Size")
        urls=[]
        if m and m["Size"]==size and (not sha or sha==m["Sha256"]):
            sha=sha or m["Sha256"]
            urls.append(f"{MODELSCOPE}/api/v1/models/{repo}/repo?"+urlencode({"Revision":m["Revision"],"FilePath":name}))
            urls.append(f"{MODELSCOPE}/api/v1/models/{repo}/repo?"+urlencode({"Revision":"master","FilePath":name}))
        if hf.get("sha") and h:
            urls.append(f"{MIRROR}/{repo}/resolve/{hf['sha']}/{name}")
        assert size and urls,(repo,name)
        path=destination/name
        location=ranged_model(urls,path,size,sha) if size>=64*1024*1024 and sha else download(urls,path,size,sha)
        print(f"verified {repo}/{name}: {size} bytes via {urlparse(location).hostname or location}",flush=True)
        return {"name":name,"size":size,"sha256":checksum(path),"source_host":urlparse(location).hostname or location,
                "modelscope_revision":m.get("Revision"),"hf_lfs_sha256":lfs.get("sha256") or lfs.get("oid")}

    with ThreadPoolExecutor(max_workers=4) as executor:
        files=list(executor.map(fetch,selected))
    write_json(manifest,{"official_repo":repo,"hf_revision":hf.get("sha"),"files":files,"license":"Apache-2.0"})
    add_decision(ROOT,f"下载 {repo}","官方发布者的国内 ModelScope / HF 镜像",f"校验 {len(files)} 个文件的大小与 SHA-256，逐文件来源见 DOWNLOAD.json。")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true",help="The smoke test uses the same frozen model files")
    parser.add_argument("--model",choices=IDS)
    args=parser.parse_args()
    if args.model:
        prepare(args.model)
    else:
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(prepare,IDS))


if __name__=="__main__":
    main()

