import traci
import matplotlib.pyplot as plt


def env1():
    traci.start(["sumo-gui", "--step-length", '0.1', "--lateral-resolution", "6", "-c",
                 "C:\\Users\\11616\\Desktop\\FNI_RL\\sumo\\route_confi_1.sumocfg",
                 "--random"])

    # Add a vehicle
    vehicle_id = "v0"
    # Add a vehicle with the defined route
    traci.vehicle.add(vehID=vehicle_id, typeID='AV', routeID='route0', depart=0, departLane=1, departSpeed=30)
    traci.simulationStep()
    # traci.vehicle.setDecel(vehicle_id, 3)
    # Simulate for some time
    time = []
    velocity = []
    for step in range(500):
        # if step > 10:
        time.append(step)
        velocity.append(traci.vehicle.getSpeed('v0'))
        print(step, traci.vehicle.getSpeed('v0'))
        traci.simulationStep()
    plt.plot(time, velocity)
    plt.show()
    # Close the connection to TRACI
    traci.close()


env1()
