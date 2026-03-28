"""
这个文件直接与sumo进行交互，并将处理得到的数据传递给强化学习包装的环境
"""
import sys
import os
import traci
import math


class GetTraciData(object):
    def __init__(self):
        self.Check()
        self.sumocfgfile = r"C:\Users\11616\Desktop\FNI_RL\sumo\route_confi.sumocfg"  # 定义配置文件的位置
        self.render_cmd = "sumo"  # 默认不可视化
        self.step_length = "0.1"  # 默认仿真步长为0.1
        self.av_id = 'DRL_AV'  # 定义自动驾驶车辆的ID，用来控制与获取自动驾驶车辆数据
        self.lateral_resolution = "36"
        self.lane_width = [3.6, 3.6, 3.6]  # 默认车道宽度
        # A Reinforcement Learning Based Approach for Automated Lane Change Maneuvers
        self.maxspeed = 120  # km/h  # An Integrated Model for Autonomous Speed and Lane Change Decision-Making Based on Deep Reinforcement Learning
        self.preheat_time = 0
        self.minspeed = 80  # km/h
        self.state_last = []  # 存储上一步的状态，用于计算

    def StartSimulation(self, Ifupdata=False, seed=1, env_type=0):
        """
        启动仿真
        :return:
        """
        if env_type == 1:
            self.sumocfgfile = r"C:\Users\11616\Desktop\FNI_RL\sumo\route_confi_1.sumocfg"
        elif env_type == 2:
            self.sumocfgfile = r"C:\Users\11616\Desktop\FNI_RL\sumo\route_confi_2.sumocfg"
        else:
            pass
        # 此处与render有关，需要改变sumo-gui的值
        if Ifupdata:
                traci.start([self.render_cmd, "--step-length", self.step_length, "--lateral-resolution", "6", "-c", self.sumocfgfile,
                "--seed", str(seed)])
        else:
            traci.start(
                [self.render_cmd, "--step-length", self.step_length, "--lateral-resolution", "6", "-c", self.sumocfgfile,
                "--random"])

    def StepSimulation(self, action):
        """
        每一步进行仿真
        :return: 主车的当前状态
        """
        # 对action内容进行解析
        self.ControlVehicle(action)  # 首先进行状态修改
        traci.simulationStep()

    def GetState(self):
        """
        获取相应的状态，作为状态输入至DRL
        :return: 相对距离（纵向以及横向）以及相对速度
        """
        # 返回的距离不使用，使用自己计算的当前时刻的距离，不加入MinGap
        left_front_info = traci.vehicle.getNeighbors(self.av_id, 0b00000010)  # 此处的意思的二进制
        left_rear_info = traci.vehicle.getNeighbors(self.av_id, 0b00000000)
        right_front_info = traci.vehicle.getNeighbors(self.av_id, 0b00000011)
        right_rear_info = traci.vehicle.getNeighbors(self.av_id, 0b00000001)

        # 获取前方车辆
        leader_info = (traci.vehicle.getLeader(self.av_id, 0),)  # 为了格式与其他车辆匹配

        # 此处需要判断前方有无车辆

        # info存储车辆信息
        info = [leader_info if leader_info[0] is not None else (), left_front_info, left_rear_info, right_front_info,
                right_rear_info]
        state = self.GetSurround(info)
        self.state_last = state  # 用于下一个时间步长
        # 返回状态
        return state

    def ControlVehicle(self, action):
        """
        此处对车辆进行控制，包括换道与加减速
        换道使用子车道模型
        需要关闭自带的跟随模型以及换道模型
        加速度由输出的动作稍微处理得到，而是否换需要判断当前车道再决定是否需要进行换道终点的横向坐标
        :param action: DRL输出动作
        :return:
        """
        # 首先获取车道编号 0 1 2
        LaneId = traci.vehicle.getLaneIndex(self.av_id)
        if action[0] is not None:
            # print("Lane control")
            # 计算换道之后的车道
            LaneID_Target = LaneId + action[0]
            LaneID_Target = LaneID_Target if (0 <= LaneID_Target <= 2) else (0 if LaneID_Target < 0 else 2)

            # 计算换道距离，以当前车道为基准  负向右，正向左
            LaneChange_Distance = (LaneID_Target - LaneId) * (self.lane_width[LaneId] + self.lane_width[LaneID_Target]) \
                              / 2 - traci.vehicle.getLateralLanePosition(self.av_id)

            traci.vehicle.changeSublane(self.av_id, LaneChange_Distance)  # 换道距离

        # 设置速度下限，避免速度过低而停车导致陷入探索失败问题
        action_speed = action[1]
        speed_av = traci.vehicle.getSpeed(self.av_id)

        if speed_av + float(self.step_length) * action[1] < self.minspeed / 3.6:
            action_speed = (- speed_av + self.minspeed / 3.6) / float(self.step_length)

        # 限制最高速度，防止超速
        if speed_av + float(self.step_length) * action[1] > self.maxspeed / 3.6:
            action_speed = (self.maxspeed / 3.6 - speed_av) / float(self.step_length)
        # 不知道为什么加速度得要双倍才可以达到
    #這裡報錯了
        # traci.vehicle.setAcceleration(self.av_id, 2 * action_speed, 0.1)  # 加速度变化时间
    ##此處為新代碼
        # --- 修改开始 ---
# 获取当前速度
        current_speed = traci.vehicle.getSpeed(self.av_id)
# 根据公式 v_new = v_old + a * t 计算目标速度 (这里 t=0.1s, a = 2 * action_speed)
        new_speed = current_speed + (2 * action_speed) * 0.1
# 设置新速度 (确保速度不小于0)
        traci.vehicle.setSpeed(self.av_id, max(0.0, new_speed))
# --- 修改结束 ---

    def GetSurround(self, info):
        """
        获取相对距离 x与y，并且凭借为state
        :param info:
        :return:相对距离（纵向以及横向）
        """
        # getLanePosition是车道的距离，也就是一条新的车道开始，距离从0计算
        # 获取自车信息
        accelerate_av = traci.vehicle.getAcceleration(self.av_id)
        velocity_av = traci.vehicle.getSpeed(self.av_id)
        angel_av = traci.vehicle.getAngle(self.av_id) - 90

        state = [velocity_av, accelerate_av, angel_av]

        # 获取自动驾驶车辆的相关信息，到两侧车道边界线的距离
        LaneId = traci.vehicle.getLaneIndex(self.av_id)
        y_av = traci.vehicle.getLateralLanePosition(self.av_id)
        width_av = traci.vehicle.getWidth(self.av_id)
        position_av = traci.vehicle.getPosition(self.av_id)

        if LaneId == 0:  # 计算到车道边界线的距离，左正右负
            width_left = self.lane_width[0] / 2 - y_av + self.lane_width[1] + self.lane_width[2] - width_av / 2
            width_right = -self.lane_width[0] / 2 - y_av + width_av / 2
        if LaneId == 2:
            width_left = self.lane_width[2] / 2 - y_av - width_av / 2
            width_right = -self.lane_width[2] / 2 - y_av + width_av / 2 - self.lane_width[1] - self.lane_width[0]
        else:
            width_left = self.lane_width[1] / 2 - y_av - width_av / 2 + self.lane_width[2]
            width_right = -self.lane_width[1] / 2 - y_av + width_av / 2 - self.lane_width[0]

        # 获取相对距离，此时假定感知距离只有100m
        for i in range(0, len(info)):
            if len(info[i]) == 0:
                state.append(100)
                state.append(0 if i == 0 else (width_left if i // 3 == 0 else width_right))
                state.append(self.maxspeed/3.6)
            else:
                position = traci.vehicle.getPosition(info[i][0][0])
                length = traci.vehicle.getLength(info[i][0][0])
                width = traci.vehicle.getWidth(info[i][0][0])
                distance_x = position[0] - position_av[0] - length * (position[0] - position_av[0]) / abs(
                    position[0] - position_av[0] + 0.000001)
                distance_y = position[1] - position_av[1] - 0.5 * (width_av + width) * (
                        position[1] - position_av[1]) / abs(position[1] - position_av[1] + 0.000001)

                # 判断是不是100m之内
                if abs(distance_x) <= 100:
                    state.append(distance_x)
                    state.append(distance_y)
                    state.append(self.GetVelocity(info[i][0][0]))
                else:
                    state.append(100 * distance_x / abs(distance_x))
                    state.append(0 if i == 0 else (width_left if i // 3 == 0 else width_right))
                    state.append(self.maxspeed/3.6)
        return state

    def GetVelocity(self, sv_id):
        """
        获取相对速度
        :param sv_id:
        :return: 相对速度
        """
        velocity = traci.vehicle.getSpeed(sv_id)
        velocity_av = traci.vehicle.getSpeed(self.av_id)
        return velocity_av - velocity  # 此刻计算相对速度

    def CloseSimulation(self):
        """
        关闭仿真
        :return:
        """
        traci.close()

    def Preheat(self, time_length=0, lanechange_model_off=True):
        """
        预热，预热时间由参数决定
        :param time_length: 预热时间,默认不预热
        并且关闭换道模型以及跟随模型
        :return:state, {}
        """
        traci.simulationStep(time_length)
        self.preheat_time = time_length  # 更新预热时间

        # 此处需要判断self.av_id有没有出现，没有的话继续向下仿真，直至需要的车辆出现
        while False if self.av_id in traci.vehicle.getIDList() else True:
            traci.simulationStep()
            self.preheat_time += float(self.step_length)
        if lanechange_model_off: traci.vehicle.setLaneChangeMode(self.av_id, 0b000000000000)
        # traci.vehicle.setLaneChangeMode(self.av_id, 0b000000000000)  # 关闭换道模型
        traci.vehicle.setSpeedMode(self.av_id, 0b00000)  # 关闭跟驰模型

        # 修正最大限速
        self.maxspeed = traci.vehicle.getMaxSpeed(self.av_id) * 3.6
        if self.render_cmd == "sumo-gui": traci.gui.trackVehicle("View #0", self.av_id)  # 对自动驾驶车辆进行跟踪，将自动驾驶车辆作为主视角

    def CollisionDetection(self):
        """
        碰撞检测，判断是否发生碰撞，如果发生碰撞，则返回True
        :return:
        """
        Collision_List = traci.simulation.getCollidingVehiclesIDList()
        done_collision = self.av_id in Collision_List
        return done_collision

    def GetTimeDone(self, simulation_time):
        # 此处再计算仿真时间到达多少秒
        done_step = False
        time_length = traci.simulation.getTime()  # 得到当前仿真时间
        if time_length >= self.preheat_time + simulation_time:
            done_step = True  # 如果仿真运行到了指定的时间则终止环境
        return done_step

    def RuleModel(self):
        """
        使用IDM与MOBIL进行求解，在上一个步长结束时，需要计算规则算法，用于下一个步长的决策
        :return:
        """
        action_rule = [1, 0]
        # IDM
        # 期望距离
        a_max, d_min, T, b, v = 3, 2, 1.1, 3, self.state_last[0]
        delta_v = self.state_last[5]  # x, y, v
        distance_expect = d_min + T * v + v * delta_v / (2 * math.sqrt(a_max * b))
        # 加速度
        action_rule[1] = a_max * (1 - (v * 3.6 / self.maxspeed) ** 4 - (distance_expect / self.state_last[3]) ** 2)

        # 最大加速度不能超越
        #  action_rule[1] = math.floor(action_rule[1] + 3 if -3 < action_rule[1] < 4 else 0 if action_rule[1] < 0 else 7)
        action_rule[1] = action_rule[1] + 3 if -3 < action_rule[1] < 3 else 0 if action_rule[1] < 0 else 6
        # 感知距离100m,+3因为是对应多做空间

        # 获取当前车辆速度以及加速度
        velocity = traci.vehicle.getSpeed(self.av_id)
        acceleration = traci.vehicle.getAcceleration(self.av_id)
        road_id = traci.vehicle.getLaneIndex(self.av_id)
        # MOBIL，不换道则是最安全的
        return action_rule, velocity, acceleration, road_id

    @staticmethod
    def Check():
        # 检测是否已经添加环境变量
        if 'SUMO_HOME' in os.environ:
            tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
            sys.path.append(tools)
        else:
            sys.exit("please declare environment variable 'SUMO_HOME'")


if __name__ == '__main__':
    gtd = GetTraciData()
    gtd.StartSimulation()
    gtd.Preheat(57)
    gtd.GetSurround()
    gtd.CloseSimulation()
