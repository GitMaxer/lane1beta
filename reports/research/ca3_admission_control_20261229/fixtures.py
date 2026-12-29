# base, hand-labelled meaning-preserving paraphrase, meaning-changing contrast.
# Same fixed families for both independent native encoder/readout seeds.
FAMILIES = (
 ("negate", "The copper switch is active.", "The copper switch is functioning.", "The copper switch is not active."),
 ("absence", "The glass vessel has fuel.", "Fuel is present in the glass vessel.", "The glass vessel has no fuel."),
 ("direction", "Transfer water from the reservoir to the tank.", "Move water from the reservoir into the tank.", "Transfer water from the tank to the reservoir."),
 ("agency", "The doctor follows the pilot.", "The pilot is followed by the doctor.", "The pilot follows the doctor."),
 ("ownership", "The captain owns the bicycle.", "The bicycle belongs to the captain.", "The mechanic owns the bicycle."),
 ("order", "The red lamp flashes before the blue lamp.", "The blue lamp flashes after the red lamp.", "The red lamp flashes after the blue lamp."),
 ("quantifier", "Every metal box is sealed.", "All metal boxes are sealed.", "No metal box is sealed."),
 ("boolean", "The valve requires pressure and heat.", "The valve needs both heat and pressure.", "The valve requires pressure or heat."),
 ("preposition", "The parcel is on the cabinet.", "The parcel sits atop the cabinet.", "The parcel is in the cabinet."),
 ("modal", "The operator can open the gate.", "The operator is able to open the gate.", "The operator cannot open the gate."),
 ("comparison", "The silver rod is longer than the copper rod.", "The copper rod is shorter than the silver rod.", "The silver rod is shorter than the copper rod."),
 ("referent", "The green battery powers the motor.", "The motor draws power from the green battery.", "The green battery powers the sensor."),
)
