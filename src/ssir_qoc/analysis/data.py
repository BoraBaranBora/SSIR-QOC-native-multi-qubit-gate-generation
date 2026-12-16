"""Shared validation of recorded optimizer termination."""
def check(ok, msg):
    if not ok: raise ValueError(msg)

def validate_termination(metadata, budget, label):
    """Accept exhaustion or documented CMA-ES objective convergence."""
    count = int(metadata['total_function_evaluations'])
    reason = metadata.get('termination_reason', '')
    check(metadata['publication_run_status'] == 'complete',
          f'{label}: run not complete ({metadata["publication_run_status"]})')
    check(0 < count <= budget,
          f'{label}: evaluation count {count} outside budget {budget}')
    if count < budget:
        check(reason.strip() == 'Convergence of the FoM (fatol).',
              f'{label}: unexpected early termination ({count}/{budget}): {reason!r}')
    return count
