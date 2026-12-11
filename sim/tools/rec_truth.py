# records /sim/truth and /est/state side by side (both stamped on the sim clock) to a CSV,
# and /sim/motors to <csv>.motors.csv
import os, signal, sys
import rclpy
from aigp_msgs.msg import EstimatorState
from std_msgs.msg import Float64MultiArray
rclpy.init()
n = rclpy.create_node("rec_truth")
out = open(sys.argv[1], "w", buffering=1)
out.write("src,t,pn,pe,pd,vn,ve,vd,roll,pitch,yaw\n")
mot = open(sys.argv[1].replace(".csv", ".motors.csv"), "w", buffering=1)
mot.write("t,m0,m1,m2,m3,wx,wy,wz,f0,f1,f2,f3\n")
def cb(src):
    def f(m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        out.write(",".join([src, f"{t:.4f}"] + [f"{x:.4f}" for x in (*m.p, *m.v, *m.rpy)]) + "\n")
    return f
for topic, src in (("/sim/truth", "truth"), ("/est/state", "est")):
    n.create_subscription(EstimatorState, topic, cb(src), 10)
n.create_subscription(Float64MultiArray, "/sim/motors",
                      lambda m: mot.write(",".join(f"{x:.4f}" for x in m.data) + "\n"), 1000)
def stop(*_):
    out.close(); mot.close(); os._exit(0)
signal.signal(signal.SIGTERM, stop)
try:
    rclpy.spin(n)
except KeyboardInterrupt:
    pass
out.close()
mot.close()
