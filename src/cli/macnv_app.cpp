/*
 * macnv CLI: src/cli/macnv_app.cpp
 */

#include "cli/macnv_app.h"
#include "cli/json.h"
#include "cli/macnv_runtime.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace macnv::cli
{
namespace
{

const AppRecipeInfo *find_app(const std::string &name)
{
	for (const auto &a : known_app_recipes()) {
		if (name == a.name)
			return &a;
	}
	return nullptr;
}

void print_app_usage(FILE *out)
{
	std::fprintf(
		out,
		"Usage: macnv app <subcommand> [app] [args...]\n"
		"\n"
		"Subcommands:\n"
		"  list [--json]               List recipes and their install state\n"
		"  install <app> [options...]  Build the recipe into <prefix>/apps/<app>/\n"
		"  run     <app> [args...]     Run the app on the NVIDIA GPU\n"
		"  serve   <app> [args...]     Start the app's server\n"
		"  bench   llama [args...]     Run llama-bench\n"
		"  bottle  gaming <cmd> [...]  Route CrossOver bottles through the NVIDIA GPU\n"
		"  remove  <app>               Delete <prefix>/apps/<app>/ only\n"
		"\n"
		"Apps: llama (llama.cpp), sd (stable-diffusion.cpp), gaming (Wine/CrossOver +\n"
		"      DXVK + vkd3d-proton).\n"
		"Pass --help after the app name for the recipe's own options.\n");
}

/* Run a recipe script through bash (staged copies may lack the executable bit). */
int exec_recipe_script(const std::string &script, const std::vector<std::string> &args)
{
	if (!is_regular_file(script)) {
		std::fprintf(stderr, "macnv app: recipe script not found: %s\n", script.c_str());
		return 1;
	}
	std::vector<std::string> argv = {"/bin/bash", script};
	argv.insert(argv.end(), args.begin(), args.end());
	std::vector<char *> cargv;
	cargv.reserve(argv.size() + 1u);
	for (const auto &s : argv)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);
	std::fflush(stdout);
	::execv(cargv[0], cargv.data());
	std::fprintf(stderr, "macnv app: cannot run %s: %s\n", script.c_str(),
	             std::strerror(errno));
	return 127;
}

std::string known_app_names()
{
	std::string out;
	for (const auto &a : known_app_recipes()) {
		if (!out.empty())
			out += ", ";
		out += a.name;
	}
	return out;
}

} /* namespace */

const std::vector<AppRecipeInfo> &known_app_recipes()
{
	static const std::vector<AppRecipeInfo> kApps = {
		{"llama", "llama.cpp on the NVIDIA GPU (CUDA backend, optional Apple GPU split)",
	         "llama-server", true},
		{"sd", "stable-diffusion.cpp on the NVIDIA GPU (CUDA backend)", "sd-cli", false},
		{"gaming", "Windows games via Wine/CrossOver + DXVK/vkd3d-proton (Vulkan)",
	         "macnv-wine", false},
	};
	return kApps;
}

bool is_known_app_recipe(const std::string &name)
{
	return find_app(name) != nullptr;
}

std::string app_target_prefix(const InstallPaths &paths)
{
	if (paths.mode == LayoutMode::Installed)
		return strip_trailing_slashes(paths.root);
	return default_install_prefix();
}

std::string app_install_dir(const InstallPaths &paths, const std::string &app_name)
{
	return app_target_prefix(paths) + "/apps/" + app_name;
}

std::string find_app_recipe_dir(const InstallPaths &paths, const std::string &app_name)
{
	if (!is_known_app_recipe(app_name))
		return {};
	const std::string installed = paths.libexec_dir + "/recipes/" + app_name;
	if (paths.mode == LayoutMode::Installed && is_directory(installed))
		return installed;
	const std::string in_tree = paths.root + "/recipes/" + app_name;
	if (paths.mode == LayoutMode::InTree && is_directory(in_tree))
		return in_tree;
	InstallManifest m;
	if (load_install_manifest(paths.manifest_path, m) == 0 && !m.source_root.empty()) {
		const std::string from_src =
			strip_trailing_slashes(m.source_root) + "/recipes/" + app_name;
		if (is_directory(from_src))
			return from_src;
	}
	return {};
}

bool is_app_installed(const InstallPaths &paths, const std::string &app_name)
{
	const AppRecipeInfo *app = find_app(app_name);
	if (!app)
		return false;
	const std::string bin = app_install_dir(paths, app_name) + "/bin/" + app->sentinel_bin;
	return is_regular_file(bin) && ::access(bin.c_str(), X_OK) == 0;
}

int remove_app_from_prefix(const InstallPaths &paths, const std::string &app_name, std::string *err)
{
	if (!is_known_app_recipe(app_name)) {
		if (err)
			*err = "unknown app '" + app_name + "'";
		return -EINVAL;
	}
	const std::string dir = app_install_dir(paths, app_name);
	const int rc = remove_path_tree_nofollow(dir);
	if (rc != 0 && err)
		*err = "cannot remove " + dir + ": " + std::strerror(-rc);
	return rc;
}

std::string format_app_list_json(const InstallPaths &paths)
{
	JsonValue root = JsonValue::make_object();
	root["prefix"] = app_target_prefix(paths);
	JsonValue arr = JsonValue::make_array();
	for (const auto &a : known_app_recipes()) {
		JsonValue obj = JsonValue::make_object();
		obj["name"] = a.name;
		obj["description"] = a.description;
		obj["installed"] = is_app_installed(paths, a.name);
		obj["bin_dir"] = app_install_dir(paths, a.name) + "/bin";
		const std::string recipe = find_app_recipe_dir(paths, a.name);
		obj["recipe_dir"] = recipe.empty() ? JsonValue(nullptr) : JsonValue(recipe);
		arr.push_back(std::move(obj));
	}
	root["apps"] = std::move(arr);
	return json_dumps_python(root) + "\n";
}

int cmd_app(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty()) {
		print_app_usage(stderr);
		return 2;
	}
	const std::string &sub = args[0];
	if (sub == "-h" || sub == "--help" || sub == "help") {
		print_app_usage(stdout);
		return 0;
	}
	if (sub == "list") {
		bool json_out = false;
		for (size_t i = 1u; i < args.size(); ++i) {
			if (args[i] == "--json") {
				json_out = true;
			} else if (args[i] == "-h" || args[i] == "--help") {
				std::printf("Usage: macnv app list [--json]\n");
				return 0;
			} else {
				std::fprintf(stderr, "macnv app list: unknown option '%s'\n",
				             args[i].c_str());
				return 2;
			}
		}
		if (json_out) {
			const std::string out = format_app_list_json(paths);
			std::fwrite(out.data(), 1u, out.size(), stdout);
			return 0;
		}
		std::printf("Opt-in app recipes (prefix: %s):\n", app_target_prefix(paths).c_str());
		for (const auto &a : known_app_recipes())
			std::printf("  %-6s %-15s %s\n", a.name,
			            is_app_installed(paths, a.name) ? "[installed]"
			                                            : "[not installed]",
			            a.description);
		return 0;
	}

	if (sub != "install" && sub != "run" && sub != "serve" && sub != "bench" &&
	    sub != "remove" && sub != "bottle") {
		std::fprintf(stderr, "macnv app: unknown subcommand '%s'\n", sub.c_str());
		print_app_usage(stderr);
		return 2;
	}
	if (args.size() < 2u) {
		std::fprintf(stderr, "macnv app %s: missing app name (expected %s)\n", sub.c_str(),
		             known_app_names().c_str());
		return 2;
	}
	const std::string &app = args[1];
	const AppRecipeInfo *info = find_app(app);
	if (!info) {
		std::fprintf(stderr, "macnv app %s: unknown app '%s' (expected %s)\n", sub.c_str(),
		             app.c_str(), known_app_names().c_str());
		return 2;
	}
	const std::string prefix =
		sub == "bottle" && paths.mode == LayoutMode::Installed
			? strip_trailing_slashes(resolve_stable_service_paths(paths).root)
			: app_target_prefix(paths);

	if (sub == "bottle" && app != "gaming") {
		std::fprintf(stderr, "macnv app bottle: only the gaming recipe has bottles\n");
		return 2;
	}
	if (sub == "remove") {
		if (args.size() > 2u) {
			std::fprintf(stderr, "macnv app remove: unexpected argument '%s'\n",
			             args[2].c_str());
			return 2;
		}
		std::string err;
		if (remove_app_from_prefix(paths, app, &err) != 0) {
			std::fprintf(stderr, "macnv app remove: %s\n", err.c_str());
			return 1;
		}
		std::printf("Removed %s\n", app_install_dir(paths, app).c_str());
		return 0;
	}
	if (sub == "bench" && !info->has_bench) {
		std::fprintf(stderr, "macnv app bench: '%s' has no benchmark (supported: llama)\n",
		             app.c_str());
		return 2;
	}

	const std::string recipe_dir = find_app_recipe_dir(paths, app);
	if (recipe_dir.empty()) {
		std::fprintf(stderr, "macnv app: recipe '%s' not found under %s or %s\n",
		             app.c_str(), (paths.libexec_dir + "/recipes").c_str(),
		             (paths.root + "/recipes").c_str());
		return 1;
	}
	std::vector<std::string> pass = {"--prefix", prefix};
	if (sub == "bottle") {
		pass.insert(pass.end(), args.begin() + 2, args.end());
		return exec_recipe_script(recipe_dir + "/bottle.sh", pass);
	}
	if (sub == "install") {
		pass.insert(pass.end(), args.begin() + 2, args.end());
		return exec_recipe_script(recipe_dir + "/install.sh", pass);
	}

	bool asking_help = false;
	for (size_t i = 2u; i < args.size() && args[i] != "--"; ++i)
		asking_help = asking_help || args[i] == "-h" || args[i] == "--help";
	if (!asking_help && !is_app_installed(paths, app)) {
		std::fprintf(stderr,
		             "macnv app %s: '%s' is not installed in %s.\n"
		             "Install it first with: macnv app install %s\n",
		             sub.c_str(), app.c_str(), app_install_dir(paths, app).c_str(),
		             app.c_str());
		return 1;
	}
	pass.push_back(sub);
	/* Consume one leading "--" separator; a second one belongs to the recipe. */
	const auto first = args.begin() + 2 + (args.size() > 2u && args[2] == "--" ? 1 : 0);
	pass.insert(pass.end(), first, args.end());
	return exec_recipe_script(recipe_dir + "/run.sh", pass);
}

static void print_gaming_usage(FILE *out)
{
	std::fprintf(
		out,
		"Usage: macnv gaming <command> [args...]\n"
		"\n"
		"Commands:\n"
		"  install [args...]                        Same as: macnv app install gaming\n"
		"  bottle  <list|status|enable|disable> ... Route CrossOver bottles through the\n"
		"                                           NVIDIA GPU (same as: macnv app bottle "
		"gaming)\n"
		"  run     [args...]                        Same as: macnv app run gaming\n"
		"\n"
		"Run 'macnv gaming <command> --help' for command options.\n");
}

int cmd_gaming(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty()) {
		print_gaming_usage(stderr);
		return 2;
	}
	const std::string &sub = args[0];
	if (sub == "-h" || sub == "--help" || sub == "help") {
		print_gaming_usage(stdout);
		return 0;
	}
	if (sub != "install" && sub != "bottle" && sub != "run") {
		std::fprintf(stderr, "macnv gaming: unknown command '%s'\n", sub.c_str());
		print_gaming_usage(stderr);
		return 2;
	}
	std::vector<std::string> app_args = {sub, "gaming"};
	app_args.insert(app_args.end(), args.begin() + 1, args.end());
	return cmd_app(paths, app_args);
}

} /* namespace macnv::cli */
