import random, time, torch
from model import ModelRunner
from engine import static_batch, continuous_batch

BATCH = 8

def make_workload(n=32, seed=0):
    random.seed(seed)                          
    limits = [256 if i % 4 == 0 else 32 for i in range(n)]
    prompts = ["Write a short story about a robot."] * n
    return prompts, limits

def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0

def run_static(runner, prompts, limits):
    for i in range(0, len(prompts), BATCH):        
        group_prompts = prompts[i:i + BATCH]       
        group_limits = limits[i:i + BATCH]         
        static_batch(group_prompts, runner.model, runner.tok,
                     max_new_tokens=max(group_limits))
    

def run_continuous(runner, prompts, limits):
    continuous_batch(prompts, runner.model, runner.tok,
                     max_batch=BATCH, max_new_tokens=limits, stop_at_eos=False)

if __name__ == "__main__":
    runner = ModelRunner()
    prompts, limits = make_workload()
    useful = sum(limits)                     

    run_continuous(runner, prompts[:BATCH], [8] * BATCH)  

    t_static = timed(lambda: run_static(runner, prompts, limits))
    t_cont   = timed(lambda: run_continuous(runner, prompts, limits))
    print(f"static:     {t_static:.2f}s, {useful / t_static:.1f} useful tok/s")
    print(f"continuous: {t_cont:.2f}s, {useful / t_cont:.1f} useful tok/s")