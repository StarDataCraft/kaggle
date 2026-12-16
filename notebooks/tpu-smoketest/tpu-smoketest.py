import json, time, subprocess, sys, os
out = {}
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e: return str(e)
out['pip'] = sh("pip list 2>/dev/null | grep -i -E '^(jax|jaxlib|flax|torch|torch-xla|torch_xla|libtpu|transformers|tensorflow|peft|optax) '")
out['env_tpu'] = {k: v for k, v in os.environ.items() if 'TPU' in k or 'XLA' in k}
try:
    import jax, jax.numpy as jnp
    out['jax_devices'] = [str(d) for d in jax.devices()]
    n = 8192
    a = jnp.ones((n, n), dtype=jnp.bfloat16)
    f = jax.jit(lambda x: x @ x)
    f(a).block_until_ready()
    t = time.time()
    for _ in range(10): f(a).block_until_ready()
    dt = (time.time() - t) / 10
    out['jax_matmul_tflops_single_device'] = round(2 * n**3 / dt / 1e12, 1)
except Exception as e:
    out['jax_error'] = repr(e)[:400]
try:
    import torch_xla.core.xla_model as xm
    out['torch_xla_device'] = str(xm.xla_device())
except Exception as e:
    out['torch_xla_error'] = repr(e)[:300]
os.makedirs('/kaggle/working', exist_ok=True)
json.dump(out, open('/kaggle/working/tpu_smoketest.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
