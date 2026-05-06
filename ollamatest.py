import subprocess
inp=input("Enter your input: ")
subprocess.run('ollama run llama3:8b \'' + inp + '\'', shell=True, check=True)