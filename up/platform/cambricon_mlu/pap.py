"""Loader settings for the PAP detector on MLU590."""


def loader_options(training, workers):
    # Avoid forking a process with an initialized MLU runtime.
    if not workers:
        return {}
    return {"multiprocessing_context": "spawn", "persistent_workers": training}
