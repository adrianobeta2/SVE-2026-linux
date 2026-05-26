import subprocess
#serial_autorizado = "1793725013402"
serial = subprocess.getoutput("cat /proc/device-tree/serial-number")
#serial = serial.replace('\x00','').strip()
print(repr(serial))
#print("Atual:", repr(serial))
#print("Autorizado:", repr(serial_autorizado))
#print("Igual:", serial == serial_autorizado)
print("Jetson Serial:", serial)