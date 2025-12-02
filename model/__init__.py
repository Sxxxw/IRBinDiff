import os
import importlib
local_dir = os.path.dirname(__file__)
namespace = "model"


for file in os.listdir( os.path.dirname(__file__)):
	path = os.path.join(local_dir, file)
	if (
			not file.startswith("_")
			and not file.startswith(".")
			and (file.endswith(".py") or os.path.isdir(path))
	):
		task_name = file[: file.find(".py")] if file.endswith(".py") else file
		importlib.import_module(namespace + "." + task_name)
