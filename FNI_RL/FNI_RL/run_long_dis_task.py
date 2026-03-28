import sys
import os

# 获取当前脚本所在目录的上一级目录 (即项目根目录)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
#以下为源代码
import pandas as pd
import random as rn
import matplotlib.pyplot as plt
import argparse
from fnirl import *
import os
from RL_improve import highway_env_im

parser = argparse.ArgumentParser()
parser.add_argument('--env_name', default="fnirl", help='name of the environment to run')
parser.add_argument('--seed', default=6)
parser.add_argument('--train_step', default=2000)
parser.add_argument('--T_horizon', default=601)
parser.add_argument('--print_interval', default=100)
parser.add_argument('--speed_range', default=33.3, help='Maximum speed')
parser.add_argument('--max_a', default=3, help='Maximum Acceleration')
parser.add_argument('--state_dim', default=18)
parser.add_argument('--action_dim', default=1)
args = parser.parse_args()

from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(r"C:\Users\11616\Desktop\FNI_RL\FNI_RL\logs\log_lane_chang_5")
# Set environment
env = highway_env_im.HighwayEnv()

# Set a random seed
# env.seed(args.seed)
np.random.seed(args.seed)
rn.seed(args.seed)
torch.manual_seed(args.seed)

model_dir_base = os.getcwd() + '/models/' + 'fnirl'
train_result_dir = os.getcwd() + '/results/' + 'fnirl'

if not os.path.exists(model_dir_base):
    os.makedirs(model_dir_base)

if not os.path.exists(train_result_dir):
    os.makedirs(train_result_dir)

def train(writer):
    # env.reset()
    alg_cfg = FNIRL.Config()
    alg = FNIRL(alg_cfg, env, state_dim=args.state_dim, action_dim=args.action_dim)

    score = 0.0
    total_reward = []
    episode = []

    v = []
    v_epi = []
    v_epi_mean = []

    cn = 0.0
    cn_epi = []

    sn = 0.0
    sn_epi = []

    i_n = 0.0
    i_n_epi = []

    n_epi = 0
    while True:
        n_epi += 1  # 这里代表轮次
        # 奖励、速度、。。、是否结束、违规检查、航线检查、碰撞
        score, v, v_epi, done, _, _, collision, train_done = alg.interaction_long_dis_task(args.T_horizon, score, v, v_epi, args.speed_range, n_epi, writer=writer)

        if collision is True:
            cn += 1

        if (n_epi+1) % args.print_interval == 0:
            print("# of episode :{}, avg score_v : {:.1f}".format(n_epi+1, score / args.print_interval))

            episode.append(n_epi+1)
            total_reward.append(score / args.print_interval)
            cn_epi.append(cn/args.print_interval)
            sn_epi.append(sn/args.print_interval)
            i_n_epi.append(i_n/args.print_interval)
            print("######cn & infraction & sn rates:", cn/args.print_interval, i_n/args.print_interval, sn/args.print_interval)

            v_mean = np.mean(v_epi)
            v_epi_mean.append(v_mean)

            v_epi = []
            score = 0.0
            cn = 0.0
            sn = 0.0
            i_n = 0.0

        if train_done:
            break
    df = pd.DataFrame([])
    df["n_epi"] = episode
    df["total_reward"] = total_reward
    df["v_epi_mean"] = v_epi_mean
    df["cn_epi"] = cn_epi
    df["sn_epi"] = sn_epi
    df["in_epi"] = i_n_epi


    plt.plot(episode, total_reward)
    plt.xlabel('episode')
    plt.ylabel('total_reward')
    plt.show()

    # env.close()


if __name__ == "__main__":
    train(writer=writer)