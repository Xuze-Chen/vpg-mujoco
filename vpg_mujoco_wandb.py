# %% 
import torch 
import torch.nn as nn  
from torch.distributions.categorical import Categorical  
from torch.distributions.normal import Normal
from torch.optim import Adam  
import numpy as np  
import gymnasium as gym  
from gymnasium.spaces import Discrete, Box  
import matplotlib.pyplot as plt
import wandb

# %% 
def mlp(sizes, activation=nn.Tanh, output_activation=nn.Identity):  
    layers = []  
    for j in range(len(sizes)-1): 
        act = activation if j < len(sizes)-2 else output_activation  
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()] 
    return nn.Sequential(*layers)  

def reward_to_go(rews):  
    n = len(rews)
    rtg = np.zeros(n)
    for i in reversed(range(n)):           
        rtg[i] = rews[i] + (rtg[i+1] if i+1 < n else 0)   
    return rtg

def gae_advantages(rews, vals, last_val, gamma=0.99, lam=0.97): 
    T = len(rews) 
    adv = np.zeros(T, dtype=np.float32) 
    running = 0.0
    for t in reversed(range(T)):       
        v_next = vals[t+1] if t+1 < T else last_val 
        delta = rews[t] + gamma * v_next - vals[t]  
        running = delta + gamma * lam * running     
        adv[t] = running
    return adv

class RunningMeanStd:
    # count表示当前这套 mean/var 背后有多少数据，因此应该给它们多大权重。
    # 目前的 mean=0、var=1 几乎不可信，只给它们极小的权重。
    # 不要让权重完全等于零，避免第一条数据把方差直接更新成 0，导致归一化时除以接近 0 而数值爆炸。
    def __init__(self, shape, epsilon=1e-4):
        self.mean  = np.zeros(shape, dtype=np.float64)   # 各维度均值
        self.var   = np.ones(shape,  dtype=np.float64)   # 各维度方差
        self.count = epsilon                         

    def update(self, x):                                 # x: 一条观测 (obs_dim,)
        # float32：4 字节，约保留 7 位有效数字，更快、更省显存，适合神经网络计算。
        # float64：8 字节，约保留 15–16 位有效数字，统计累计更准确，但更占内存。
        x = np.asarray(x, dtype=np.float64) # 把输入转成 NumPy 数组和 float64。使用 float64 是为了减少长期累计统计时的数值误差。
        delta = x - self.mean
        tot   = self.count + 1.0 # count 既是已有样本数，也就是旧统计量的权重；新 observation 的权重是 1。
        self.mean = self.mean + delta / tot   # 更新均值(增量均值公式)
        self.var  = (self.var * self.count + delta**2 * self.count / tot) / tot  # 更新方差
        self.count = tot

    def normalize(self, x, clip=10.0):                   # (x-mean)/std
        z = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        # 这样偶然出现的异常 observation 不会给网络造成巨大输入。
        return np.clip(z, -clip, clip).astype(np.float32) # np.clip 把异常大的值截断到 [-10, 10]，最后转换为 float32，与 PyTorch 网络通常使用的参数类型保持一致。

    # mean=100、std=20 存在 RunningMeanStd 里，不在神经网络权重里。如果重启后没有加载它，新的对象会恢复初始值：mean=0、std=1。
    def save(self, path):
        np.savez(path, mean=self.mean, var=self.var, count=self.count) # np.savez 把多个数组打包进一个 .npz 文件

    # 程序关闭后，把训练时算出的均值和方差重新找回来。也就是下次运行时恢复这套规则
    # 普通类方法一般需要 self，但 load() 的目的正是“从文件创建一个对象”，此时还没有 rms，所以用 @staticmethod，直接通过类调用：rms = RunningMeanStd.load("obs_rms.npz")
    # 它会在内部新建一个 RunningMeanStd 对象、填入保存的数据，然后返回这个对象。
    @staticmethod
    def load(path):                                     
        d = np.load(path) # 读取文件
        r = RunningMeanStd(d['mean'].shape) # 根据已保存均值的维度，先创建一个相同尺寸的空统计对象(会执行 __init__())，供下一步填入保存的 mean/var/count。
        r.mean, r.var, r.count = d['mean'], d['var'], float(d['count']) # float(...) 把读取出的 NumPy 数值转换成普通的 Python 小数，作为 count 使用。
        return r
    
# %% 
def train(env_name='CartPole-v1', hidden_sizes=[32], lr=1e-2,  
          epochs=50, batch_size=5000, seed=0, use_rtg=False, use_critic=False, use_gae=False, gamma=0.99, lam=0.97, bootstrap_on_truncate=True, log_std_init=-0.5, v_lr=1e-3, v_iters=80, obs_norm=False, use_wandb=False, wandb_project='vpg-halfcheetah', wandb_entity=None,
          run_name=None, wandb_tags=None):  # 这四个参数用于控制是否启用 W&B，并设置实验所属项目、运行名称和分类标签。

    if use_gae:
        use_critic = True
    if use_critic:
        use_rtg = True

    env = gym.make(env_name)  

    assert isinstance(env.observation_space, Box), \
        "This example only works for envs with continuous state spaces."
    
    is_cont = isinstance(env.action_space, Box) 

    obs_dim = env.observation_space.shape[0]  
    act_dim = env.action_space.shape[0] if is_cont else env.action_space.n

    torch.manual_seed(seed) 
    env.reset(seed=seed) 
    env.action_space.seed(seed) 

    logits_net = mlp(sizes=[obs_dim]+hidden_sizes+[act_dim])
    log_std = torch.full((act_dim,), log_std_init, requires_grad=True) if is_cont else None

    def get_policy(obs):
        out = logits_net(obs)
        if is_cont:
            return Normal(out, torch.exp(log_std)) 
        return Categorical(logits=out)

    def get_action(obs):
            a = get_policy(obs).sample()
            return a.numpy() if is_cont else a.item()

    def compute_loss(obs, act, weights):  
        logp = get_policy(obs).log_prob(act)    
        if is_cont:
            logp = logp.sum(-1) 
        return -(logp * weights).mean()  

    params = list(logits_net.parameters()) + ([log_std] if is_cont else [])
    optimizer = Adam(params, lr=lr)  

    v_net = mlp(sizes=[obs_dim, 64, 1])             
    v_optimizer = Adam(v_net.parameters(), lr=v_lr)  

    obs_rms = RunningMeanStd((obs_dim,)) if obs_norm else None
    def prep(o):                    
        if obs_rms is None:
            return o
        obs_rms.update(o)
        return obs_rms.normalize(o)

    if use_wandb:
        mode = ('gae' if use_gae else 'baseline' if use_critic else
                'rtg' if use_rtg else 'reinforce') # 判断当前算法模式，有优先级
        wandb.init(project=wandb_project, entity=wandb_entity,
                   name=run_name, tags=wandb_tags,
                   config=dict(env=env_name, mode=mode, hidden=hidden_sizes,
                               lr=lr, v_lr=v_lr, v_iters=v_iters,
                               batch=batch_size, seed=seed,
                               log_std_init=log_std_init,
                               gamma=gamma, lam=lam, obs_norm=obs_norm,
                               epochs=epochs)) # 初始化 W&B，并记录实验名称、标签和超参数
        wandb.define_metric('total_steps') # define_metric()：规定表格列名和使用规则。把 total_steps 注册为自定义步数指标，代表智能体与环境累计交互的总步数。
        wandb.define_metric('*', step_metric='total_steps') # 规定所有指标（*），如 episode_return、policy_loss 和 value_loss，都使用 total_steps 作为图表横轴

    # %% 
    def train_one_epoch(): 
        batch_obs = []  
        batch_acts = []  
        batch_weights = []  
        batch_rets = []  
        batch_lens = []  

        batch_advs = []       
        batch_vtargets = []   
        ep_start = 0          

        obs, _ = env.reset()  
        obs = prep(obs) 
        done = False  
        ep_rews = [] 

        while True:  

            batch_obs.append(obs.copy())  
            act = get_action(torch.as_tensor(obs, dtype=torch.float32))  
            obs, rew, terminated, truncated, _ = env.step(act)  
            obs = prep(obs) 
            done = terminated or truncated  
            batch_acts.append(act)  
            ep_rews.append(rew)  

            if done:  
                ep_ret, ep_len = sum(ep_rews), len(ep_rews)   
                batch_rets.append(ep_ret)  
                batch_lens.append(ep_len)  

                if use_rtg:
                    batch_weights += list(reward_to_go(ep_rews))   
                else:
                    batch_weights += [ep_ret] * ep_len                 

                if use_gae:
                    ep_obs = torch.as_tensor(np.array(batch_obs[ep_start:]), dtype=torch.float32) 
                    with torch.no_grad(): 
                        vals = v_net(ep_obs).squeeze(-1).numpy() 
                        if terminated or not bootstrap_on_truncate:
                            last_val = 0.0
                        else:
                            last_val = v_net(torch.as_tensor(obs, dtype=torch.float32)).item() 
                    a = gae_advantages(ep_rews, vals, last_val, gamma, lam)
                    batch_advs += list(a)
                    batch_vtargets += list(a + vals)
                    ep_start = len(batch_obs) 

                obs, _ = env.reset()  
                obs = prep(obs) 
                done, ep_rews = False, []  

                if len(batch_obs) > batch_size:   
                        break  

        obs_t = torch.as_tensor(np.array(batch_obs), dtype=torch.float32)   
        act_t = torch.as_tensor(np.array(batch_acts),
                                dtype=torch.float32 if is_cont else torch.int64) 
        rtg_t = torch.as_tensor(batch_weights, dtype=torch.float32)   

        ev = float('nan') 

        if use_gae:
            adv = torch.as_tensor(np.array(batch_advs), dtype=torch.float32) 
            vtarget = torch.as_tensor(np.array(batch_vtargets), dtype=torch.float32) 
            ev = (1 - adv.var() / (vtarget.var() + 1e-8)).item()   
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)     
        elif use_critic:
            v = v_net(obs_t).squeeze(-1) 
            adv = (rtg_t - v).detach() 
            ev = (1 - adv.var() / (rtg_t.var() + 1e-8)).item() 
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)     
            vtarget = rtg_t 
        else:
            adv = rtg_t
            vtarget = rtg_t 

        target_std = vtarget.std().item() 


        with torch.no_grad():
                    pi_old = get_policy(obs_t)
                    logp_old = pi_old.log_prob(act_t)
                    logp_old = logp_old.sum(-1) if is_cont else logp_old
                    ent = pi_old.entropy()
                    ent = (ent.sum(-1) if is_cont else ent).mean().item()

        optimizer.zero_grad() 
        batch_loss = compute_loss(obs=obs_t, act=act_t, weights=adv) #计算loss
        batch_loss.backward()  
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1e9).item()   
        optimizer.step() 

        
        with torch.no_grad():
            logp_new = get_policy(obs_t).log_prob(act_t)
            logp_new = logp_new.sum(-1) if is_cont else logp_new
            kl = (logp_old - logp_new).mean().item()

        v_loss = torch.tensor(0.0) 
        if use_critic:
            for _ in range(v_iters):
                v_optimizer.zero_grad()
                v_loss = ((v_net(obs_t).squeeze(-1) - vtarget) ** 2).mean() 
                v_loss.backward()
                v_optimizer.step()

        return dict(rets=batch_rets, lens=batch_lens, v_loss=v_loss.item(), steps=len(batch_obs), loss=batch_loss.item(), 
                    ent=ent, kl=kl, gnorm=grad_norm, ev=ev, tstd=target_std)

    # %% 
    rets = []
    total_steps = 0

    for i in range(epochs):  
        L = train_one_epoch()
        total_steps += L['steps']
        rets.append(np.mean(L['rets']))
        print(f"ep {i:3d} | ret {np.mean(L['rets']):8.1f} ±{np.std(L['rets']):6.1f} "
              f"| len {np.mean(L['lens']):6.1f} | ent {L['ent']:6.3f} | kl {L['kl']:7.4f} "
              f"| vloss {L['v_loss']:8.2f} | EV {L['ev']:6.3f} | tstd {L['tstd']:7.2f} "
              f"| gnorm {L['gnorm']:7.2f}")

        if use_wandb: # 每个 epoch 上传一次。
            wandb.log({
                'total_steps': total_steps,
                'epoch': i,
                'ret_mean':   float(np.mean(L['rets'])),
                'ret_std':    float(np.std(L['rets'])),
                'ep_len':     float(np.mean(L['lens'])),
                'entropy':    L['ent'],
                'kl':         L['kl'],
                'v_loss':     L['v_loss'],
                'grad_norm':  L['gnorm'],
                'ev':         L['ev'],
                'target_std': L['tstd'],
                'n_episodes': len(L['rets']),
                'actor_loss': L['loss'],
            }) # W&B 会为它们自动创建曲线。

    if obs_norm:
        fn = f"obs_rms_{env_name}_lr{lr}_ls{log_std_init}_s{seed}.npz"
        obs_rms.save(fn)
        print(f"[obs_rms] saved -> {fn} | count={obs_rms.count:.0f}")

        if use_wandb: # 上传文件
            wandb.save(fn)

    torch.save({'policy': logits_net.state_dict(),
                'hidden_sizes': hidden_sizes,
                'obs_dim': obs_dim,
                'act_dim': act_dim}, f"policy_{run_name}_final.pt")

    if use_wandb: # 结束实验
        wandb.finish()       

    return rets

# %%
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser() 
    p.add_argument('--env', type=str, default='CartPole-v1')
    p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--lam', type=float, default=0.97)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--mode', type=str, default='gae', 
                   choices=['reinforce', 'rtg', 'baseline', 'gae']) 
    p.add_argument('--hidden', type=int, nargs='+', default=[32]) 
    p.add_argument('--batch',   type=int,   default=5000)
    p.add_argument('--log_std', type=float, default=-0.5)
    p.add_argument('--vlr',     type=float, default=1e-3)
    p.add_argument('--viters',  type=int,   default=80)
    p.add_argument('--obs_norm', action='store_true') # action='store_true' 表示把 --obs_norm 设置成一个布尔开关。命令行里遇到这个参数时要执行什么操作。store_true 就是“发现它，就保存为 True”。
    p.add_argument('--wandb',   action='store_true') # 是否调用wandb
    p.add_argument('--project', type=str, default='vpg-halfcheetah') # 设置 W&B 项目名
    p.add_argument('--entity',  type=str, default=None) # 设置项目归属
    p.add_argument('--name',    type=str, default=None) # 本次 run 的名称；不指定时由 W&B 自动生成。
    p.add_argument('--tags',    type=str, nargs='*', default=None) # 接收零个或多个标签
    args = p.parse_args() 


    flags = {'reinforce': dict(),
             'rtg':       dict(use_rtg=True),
             'baseline':  dict(use_critic=True),
             'gae':       dict(use_gae=True)}[args.mode] 
    env_short = args.env.split('-')[0].lower()[:8] # 提取环境名第一个 - 前的部分，转为小写并截取前 8 个字符
    # 如果命令行提供了 --name，直接使用用户给出的名称。如果没有提供，就自动拼接一个名称。
    run_name = args.name or (
        f"vpg-{env_short}-{'norm' if args.obs_norm else 'raw'}"
        f"-{args.mode}-lr{args.lr:g}-ls{args.log_std:g}-b{args.batch}-s{args.seed}")

    train(env_name=args.env, hidden_sizes=args.hidden, lr=args.lr, lam=args.lam,
          seed=args.seed, epochs=args.epochs, batch_size=args.batch,
          log_std_init=args.log_std, v_lr=args.vlr, v_iters=args.viters, obs_norm=args.obs_norm, use_wandb=args.wandb, wandb_project=args.project, wandb_entity=args.entity,
          run_name=run_name, wandb_tags=args.tags, **flags)