"""
Brightway project setup and ecoinvent database import.

This script manages the initialization and configuration of a
Brightway project for life cycle assessment (LCA), including
the import of the ecoinvent life cycle inventory database.

The script provides functions to remove existing projects,
import ecoinvent databases, and verify the availability and
contents of databases within a Brightway project.

The default configuration uses ecoinvent version 3.8 with the
consequential system model.

Main functions
--------------
clean_project(projectName)
    Deletes an existing Brightway project and its associated
    physical data directory.

import_ecoinvent(projectName, version, system_model, reset_project)
    Creates or selects a Brightway project and imports the
    specified ecoinvent database if it is not already present.

check_project_database(projectName)
    Checks whether a Brightway project exists and contains
    non-empty databases.

Inputs
------
Brightway project configuration
    Project name, ecoinvent version, system model, and optional
    project reset setting.

ecoinvent credentials
    Username and password entered interactively when a database
    import is required.

ecoinvent database
    Life cycle inventory datasets retrieved through the
    ecoinvent release import functionality of bw2io.

Default configuration
---------------------
- Brightway project: FLP_TOP_Case_study.
- ecoinvent version: 3.8.
- System model: consequential.
- Project reset: disabled.
- Existing ecoinvent databases are not reimported.
- Credentials are requested only when an import is required.

Outputs
-------
- Brightway project configured for LCA calculations.
- Imported ecoinvent life cycle inventory database, when required.
- Console messages reporting import status and project information.
- Database verification results, including dataset counts.
- Boolean result indicating whether the project contains at
  least one non-empty database.

Notes
-----
This script prepares the Brightway database environment but does
not perform life cycle impact assessment calculations.

The ecoinvent database requires valid access credentials.

Setting reset_project=True permanently deletes the existing
Brightway project and its associated physical data before
recreating the project.
"""

import bw2data as bd
import bw2io as bi
import multiprocessing

def clean_project(projectName):
    """
    Completely remove a project (including physical data)
    """
    if projectName in bd.projects:
        print(f"\nDeleting existing project '{projectName}'...")

        # Switch to another project before deleting
        bd.projects.set_current("default")

        bd.projects.delete_project(projectName, delete_dir=True)

        print(f" Proyect '{projectName}' completely removed\n")


def import_ecoinvent(
    projectName='FLP_TOP_Case_study',
    version="3.8",
    system_model="consequential",
    reset_project=False,
):

    print("The following projects are available in Brightway:")
    print(list(bd.projects))
    
    if reset_project:
        clean_project(projectName)

    # Create project if needed
    if projectName not in bd.projects:
        bd.projects.create_project(projectName)

    bd.projects.set_current(projectName)

    # Construct expected database names
    ei_name = f"ecoinvent-{version}-{system_model}"
    bios_name = f"ecoinvent-{version}-biosphere"

    print("\nDatabases currently in this project:")
    print(list(bd.databases))

    # STOP if database already exists
    if ei_name in bd.databases:
        print(f"\nDatabase '{ei_name}' already exists in project '{projectName}'.")
        print("Skipping import.")
        # print in green
        print("\033[92m" + "Brightway already installed" + "\033[0m")
        print(bd.projects.dir)
        print(bd.__version__)

        return

    else:
        try:
            # get input from the user, print the message in bold purple
            print("")
            print("\033[1;35m" + "Please enter your credentials to access the Ecoinvent database" + "\033[0m")
            username = input('Username:')
            password = input('Password:')

            # Add use_mp=False to avoid multiprocessing issues
            bi.import_ecoinvent_release(
                version=version,
                system_model=system_model,
                username=username,
                password=password,
            )

            # This prints the directory where the current project is stored
            print(bd.projects.dir)
            print(bd.__version__)

        except Exception as e:
            print("The following error occurred:", e)
            return


def check_project_database(projectName):
    # Save current project to restore it later
    current = bd.projects.current

    if projectName not in bd.projects:
        print(f"Project '{projectName}' does not exist")
        return False

    # Switch to the project you want to check
    bd.projects.set_current(projectName)

    # Check if databases exist
    if not bd.databases:
        print(f"Project '{projectName}' has no databases")
        bd.projects.set_current(current)  # Restore original project
        return False

    # Check if databases have data
    valid_databases = []
    for dbName in bd.databases:
        db = bd.Database(dbName)
        size = len(db)
        if size > 0:
            valid_databases.append((dbName, size))

    # Restore original project
    bd.projects.set_current(current)

    if valid_databases:
        print(f"Project '{projectName}' has functional databases:")
        for dbName, size in valid_databases:
            print(f"  - {dbName}: {size} datasets")
        return True
    else:
        print(f"Project '{projectName}' has empty databases")
        return False

# This is the crucial part that prevents multiprocessing issues on Windows
if __name__ == "__main__":
    # Add freeze_support for Windows
    multiprocessing.freeze_support()
    import_ecoinvent(
        projectName='FLP_TOP_Case_study',
        version="3.8",
        system_model="consequential",
        reset_project=False,
    )

    # Check the project database
    check_project_database(projectName='FLP_TOP_Case_study')
