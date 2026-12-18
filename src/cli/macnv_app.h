/*
 * macnv CLI: src/cli/macnv_app.h
 *
 * Opt-in application recipes (`macnv app list|install|run|serve|bench|remove`):
 * isolated apps built only against an installed SDK prefix. Recipes come from
 * <prefix>/libexec/macnv/recipes/<app>/ (installed) or <repo>/recipes/<app>/
 * (source checkout); binaries live in <prefix>/apps/<app>/bin/.
 */
#ifndef MACNV_CLI_APP_H
#define MACNV_CLI_APP_H

#include "cli/macnv_paths.h"

#include <string>
#include <vector>

namespace macnv::cli
{

struct AppRecipeInfo {
	const char *name;
	const char *description;
	const char *sentinel_bin; /* installed iff <apps>/<name>/bin/<sentinel_bin> is executable */
	bool has_bench;
};

const std::vector<AppRecipeInfo> &known_app_recipes();
bool is_known_app_recipe(const std::string &name);

/*
 * SDK prefix the recipes build against: the installed prefix itself, or for a source checkout
 * $MACNV_HOME (else ~/.local/macnv), since recipes never consume a build tree.
 */
std::string app_target_prefix(const InstallPaths &paths);

/* <app_target_prefix>/apps/<name>. */
std::string app_install_dir(const InstallPaths &paths, const std::string &app_name);

/* Recipe directory (installed libexec/macnv/recipes, then <repo>/recipes); "" if absent. */
std::string find_app_recipe_dir(const InstallPaths &paths, const std::string &app_name);

bool is_app_installed(const InstallPaths &paths, const std::string &app_name);

/* Delete <prefix>/apps/<name> (never anything else). Returns 0 (also when absent) or -errno. */
int remove_app_from_prefix(const InstallPaths &paths, const std::string &app_name,
                           std::string *err = nullptr);

std::string format_app_list_json(const InstallPaths &paths);

/* CLI handler: `macnv app <list|install|run|serve|bench|remove> ...` */
int cmd_app(const InstallPaths &paths, const std::vector<std::string> &args);

/* CLI handler: `macnv gaming <install|bottle|run|bench> ...`, a shortcut for the gaming recipe. */
int cmd_gaming(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_APP_H */
