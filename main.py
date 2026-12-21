from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

try:
    while simulation_app.is_running():
        simulation_app.update()

finally:
    simulation_app.close()