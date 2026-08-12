import argparse
import torch
import gymnasium as gym
from train import mlp, RunningMeanStd

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--rms', required=True)
p.add_argument('--env', default='HalfCheetah-v5')
p.add_argument('--episodes', type=int, default=3)
p.add_argument('--out', default='videos')
args = p.parse_args()

ck = torch.load(args.ckpt, map_location='cpu')
net = mlp(sizes=[ck['obs_dim']] + list(ck['hidden_sizes']) + [ck['act_dim']])
net.load_state_dict(ck['policy'])
net.eval()

rms = RunningMeanStd.load(args.rms)  

env = gym.make(args.env, render_mode='rgb_array')
env = gym.wrappers.RecordVideo(env, video_folder=args.out,
                               name_prefix='halfcheetah',
                               episode_trigger=lambda i: True)

for ep in range(args.episodes):
    obs, _ = env.reset(seed=100 + ep)
    ret, done = 0.0, False
    while not done:
        with torch.no_grad():
            act = net(torch.as_tensor(rms.normalize(obs))).numpy()
        obs, r, term, trunc, _ = env.step(act)
        ret += r
        done = term or trunc
    print(f"episode {ep}: return {ret:8.1f}")

env.close()
print(f"mp4 -> {args.out}/")