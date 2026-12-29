FAMILIES=(("signals","signaled"),("alerts","alerted"),("notifies","notified"))
CALIBRATION=(("carpenter","teacher"),("lawyer","singer"),("farmer","baker"),("doctor","pilot"),("guard","driver"))
WITNESSES=(("librarian","chemist"),("writer","mechanic"),("surveyor","dancer"),("marine biologist","station manager"),("violinist","astronomer"))
EVALUATION=(("electrician","sculptor"),("software developer","museum curator"),("night shift nurse","train conductor"))
def active(actor,v,patient):return f"The {actor} {v} the {patient}."
def passive(actor,p,patient):return f"The {patient} is {p} by the {actor}."
