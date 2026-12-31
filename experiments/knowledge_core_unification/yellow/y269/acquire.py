"""Fixed-budget adaptive placement of one independently witnessed gain anchor."""
def choose_bracket(plan):
    """Only initial source-disjoint calibration metrics; never held labels."""
    if not plan.current() or len(plan.metrics)!=len(plan.knots)-1:raise ValueError('current gain envelope required')
    idx=max(range(len(plan.metrics)),key=lambda i:(plan.metrics[i][1]/plan.metrics[i][0],max(plan.metrics[i][2]/.1,plan.metrics[i][3]/.4),-i))
    return (plan.knots[idx][0]+plan.knots[idx+1][0])/2.
