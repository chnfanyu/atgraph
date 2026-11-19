"""The settings keys the model report knows: used, ignored, or reported as not examined."""

from atgraph import model_report


def test_a_key_is_either_used_or_ignored():
    assert not set(model_report.USED) & set(model_report.IGNORED)


def test_every_step_the_engine_has_is_checked_by_reading_its_configuration():
    from atgraph.engine.run import steps

    assert set(steps.ADAPTERS) <= set(model_report.MODELS)


def test_settings_read_by_expressions_are_found(tmp_path):
    (tmp_path / "spec.csv").write_text(
        "Description,Target,Expression\n"
        'value of time,vot,"setting(\'min_value_of_time\') + setting( ""max_value_of_time"" )"\n'
    )
    assert model_report._settings_in_expressions([tmp_path]) == {"min_value_of_time", "max_value_of_time"}
