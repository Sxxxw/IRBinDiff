from typing import Dict

_register_type = ["loss", "module", "model", "dataset", "dataloader", "arch", "indicator"]


class PluginManager:
	"""Plugin manager"""

	def __init__(self):
		self.plugin_container: Dict[str:Dict[str:object]] = {}
		for plugin_type in _register_type:
			self.plugin_container[plugin_type] = {}

	def register(self, plugin_type: str, plugin_name: str, plugin_cls):
		if plugin_type in _register_type:
			if plugin_name not in self.plugin_container[plugin_type].keys():
				self.plugin_container[plugin_type][plugin_name] = plugin_cls
			else:
				raise ValueError("Cannot register duplicate model name ({})".format(plugin_name))
		else:
			raise ValueError("Cannot register unknown plugin type ({})".format(plugin_type))

	def get(self, plugin_type: str, plugin_name: str):
		if plugin_type in self.plugin_container and plugin_name in self.plugin_container[plugin_type]:
			return self.plugin_container[plugin_type][plugin_name]
		else:
			return ValueError("No such plugins called ({},{})".format(plugin_type, plugin_name))


_DefaultPluginManager = PluginManager()


def register_plugin(plugin_type: str, plugin_name: str):
	def decorator(cls):
		_DefaultPluginManager.register(plugin_type, plugin_name, cls)
		return cls

	return decorator


def get_plugin(plugin_type: str, plugin_name: str):
	return _DefaultPluginManager.get(plugin_type, plugin_name)
