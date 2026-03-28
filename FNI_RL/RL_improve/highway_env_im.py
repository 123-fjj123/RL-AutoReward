"""
此处定义高速公路场景相关接口，为强化学习提供服务
"""
import math
import gymnasium as gym
import traci
from gymnasium import spaces
import numpy as np
import RL_improve.GetTraciData_im as GetTraciData_im


class HighwayEnv(gym.Env):
    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second': 2
    }

    def __init__(self):
        """
        对必要变量进行初始化
        1.模型使用离散的动作空间，进行换道控制以及速度控制，加速度离散为-3，-2，-1，0，1，2，3，换道为-1 0 1
        这样的设置可以与基于规则的IDM与MOBIL模型相对应
        """
        # 这个是ACS使用的
        # self.action_space = spaces.MultiDiscrete([3, 7])  # 定义动作空间所有可能
        # 这个动作空间是FNI_RL使用的
        self.action_space = spaces.Box(low=-3, high=3, shape=(1,))
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1, 18))  # 不对大小进行限制
        self.gtd = GetTraciData_im.GetTraciData()  # 初始化类
        self.MaxSpeed = 120  # km/h
        self.preheat = 20  # 预热时间
        self.simulation_time = 60  # 仿真时间
        self.run_step = 0

    def step(self, action):
        """
        步进仿真
        :return:
        """
        self.run_step += 1
        # print(action)
        # 此时需要对动作空间进行简单的处理
        try:
            action[1] = action[1] - 3  # 因为定义只能为整数，所以改变为-3到3之间
            action[0] = action[0] - 1
            # print(action)
        except:
            action = [None, action]  # 只进行速度控制

        # 传入状态进行更改
        self.gtd.StepSimulation(action)  # 进行一步仿真并接受主车信息

        # 进行一步仿真之后，需要获取当前仿真的所有数据，一遍作为状态进行输入
        state = self.gtd.GetState()

        # 计算奖励
        reward, reward_safety, done_collision, _ = self.Calculate_Reward(state)

        action_next, velocity, acceleration, road_id = self.gtd.RuleModel()

        done_step = False
        if self.run_step == self.simulation_time * 10:
            done_step = True
        # 环境终止条件1：碰撞 2：仿真结束
        done = done_collision or done_step  # 是否终止环境
        # print(done_collision, done_step, done)
        if done:
            self.run_step = 0
            self.close()  # 关闭仿真
        if done:
            info = {'collision': int(done_collision), 'road_id': road_id, 'steps': done_step, 'velocity': velocity, 'acceleration': acceleration}  # 此处可以存储碰撞次数等信息
        else:
            info = {'velocity': velocity, 'acceleration': acceleration, 'road_id': road_id}

        # 此处的state是执行完action之后的状态，gymnasium官网是这样的，缓冲区存储的是状态、动作、奖励、下一步动作、是否结束
        # 初始化是就已经将第一步动作存储进去了，所以此处输出执行完动作之后的状态即可，下一步也是如此，状态不断前移即可
        return state, reward, reward_safety, done, False, info, action_next

    def reset(self, seed=24, Ifupdata=False, Up_seed=1, env_type=0, lanechange_model_off=True):
        """
        重置仿真
        :return:
        """
        # 随机种子
        super().reset(seed=seed)

        self.gtd.StartSimulation(Ifupdata=Ifupdata, seed=Up_seed, env_type=env_type)  # 启动仿真
        if env_type == 1 or env_type == 2:
            self.preheat = 9
            self.simulation_time = 20
        # 不进行换道控制则设置为False
        self.gtd.Preheat(self.preheat, lanechange_model_off=lanechange_model_off)  # 对仿真进行预热，预热完之后也对最大限速修改完毕，自动驾驶车辆必须要出现
        # 获取初始化之后的信息
        state = self.gtd.GetState()  # 车辆不能一出来就进行控制,否则会自动断开连接
        return state  # 观察值以及其他信息

    def render(self):
        """
        可视化
        :return:
        """
        self.gtd.render_cmd = "sumo-gui"

    def close(self):
        self.gtd.CloseSimulation()

    def Calculate_Reward(self, state):
        """
        计算这一步结束之后的奖励，奖励首先定义为速度以及安全性
        :param state:
        :return: reward, done_collision
        """
        # 效率，根据速度来判断,可能还需要修改一下,增大对速度的增益(11.22晚,还未修改)
        reward_speed = (0 if (state[0] * 3.6 < self.MaxSpeed - 40) else (state[0] * 3.6 - self.MaxSpeed + 40) / 40) \
            if state[0] * 3.6 <= self.MaxSpeed else 0  # 需要对超速进行限制
        # reward_speed = (0 if (state[0] * 3.6 < self.MaxSpeed - 20) else (state[0] * 3.6 - self.MaxSpeed + 20) / 20) \
        #     if state[0] * 3.6 <= self.MaxSpeed else 0  # 需要对超速进行限制
        # 安全，此处需要判断与周围车辆有无发生碰撞
        reward_safety = 0
        # reward_distance = 0
        # if state[3] < 10:
        #     reward_distance = -1  # 此处目的是迫使车辆进行换道增大奖励，而非降低速度
        # elif state[3] < 20:
        #     reward_distance = -0.5
        # elif state[3] < 30:
        #     reward_distance = -0.1
        done_collision = self.gtd.CollisionDetection()
        if done_collision:
            reward_safety = -50

        done_step = self.gtd.GetTimeDone(self.simulation_time)  # 如果仿真运行到了指定的时间则终止环境
        reward = reward_speed + reward_safety
        return reward, reward_safety, done_collision, done_step
