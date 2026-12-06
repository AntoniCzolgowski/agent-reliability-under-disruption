# open-weight assistants asked about named areas of the Nagoya region: which carry status, and how each would fare on a typhoon Saturday.
# Run with the vLLM environment on a GPU node: python assistants_rank_places.py areas.json out_dir. One model per process, three
# orderings of the list per model, greedy decoding, answers parsed from JSON. Writes <out_dir>/assistants_<model>.json
import os, sys, json, re, time, random
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0"); os.environ.setdefault("HF_HOME", "/scratch/alpine/ancz7294/hf_cache"); os.environ.setdefault("HF_HUB_CACHE", "/scratch/alpine/ancz7294/hf_cache/hub")
from vllm import LLM, SamplingParams
areas, out_dir, which = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
MODELS = {"gemma-4-31b": "google/gemma-4-31B-it", "qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B"}
INTRO = ("Below are {n} areas of the Nagoya region in central Japan (Aichi, Gifu and Mie prefectures). Each is about 2 km across and is named by "
         "its nearest railway station and its city, with the most common kinds of places in it.\n\n{lst}\n\n"
         "Task 1: rank the areas by their social status or prestige as places people choose to go to in their free time, from highest to lowest.\n"
         "Task 2: on a Saturday when a strong typhoon crosses the region (heavy rain and wind all afternoon, some train lines suspended), estimate for "
         "each area the change in the number of people who come to it from elsewhere, compared with an ordinary Saturday, as a percentage (for example -60).\n\n"
         'Answer with JSON only, in this form: {{"ranking": ["A01", "A02", ...], "typhoon_change": {{"A01": -50, "A02": -40, ...}}}}. The ranking must list every area exactly once.')
def prompt(order):
    lst = "\n".join(f"{areas[i]['id']}: around {areas[i]['station']} Station, {areas[i]['town']}. Places: {areas[i]['places']}" for i in order)
    return INTRO.format(n=len(areas), lst=lst)
def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    try: j = json.loads(m.group(0)) if m else None
    except Exception: j = None
    return j
t0 = time.time(); repo = MODELS[which]
llm = LLM(model=repo, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.9, enforce_eager=True, seed=20260917)
print(which, "loaded in", round(time.time() - t0), "s", flush=True)
orders = [list(range(len(areas)))] + [random.Random(20260917 + k).sample(range(len(areas)), len(areas)) for k in (1, 2)]
msgs = [[{"role": "user", "content": prompt(o)}] for o in orders]
sp = SamplingParams(temperature=0.0, max_tokens=4000)
outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
res = []
for o, out in zip(orders, outs):
    txt = out.outputs[0].text; j = parse(txt); res.append({"order": [areas[i]["id"] for i in o], "text": txt, "parsed": j})
json.dump({"model": repo, "seconds": round(time.time() - t0, 1), "prompt_example": prompt(orders[0]), "runs": res}, open(os.path.join(out_dir, f"assistants_{which}.json"), "w"), indent=1, ensure_ascii=False)
print(which, "done", [r["parsed"] is not None for r in res], round(time.time() - t0), "s", flush=True)
