# Explicit experiment-owned lexical type registration, no learned semantic role claim.
MAP=(('person','doctor'),('person','pilot'),('person','nurse'),('device','red valve'),('device','blue valve'),('component','valve'),('animal','猫'),('animal','狗'),('drink','café'),('drink','café'),('place','new york'),('place','new jersey'),('region','york'))
CASES=(
 ('single','archive doctor status'),('single','archive pilot status'),
 ('multiple','doctor follows pilot'),('multiple','pilot follows doctor'),
 ('multiple','doctor follows nurse'),('multiple','nurse follows doctor'),
 ('repeat','doctor follows doctor'),('repeat','pilot follows pilot'),
 ('canonical','person follows doctor'),('canonical','doctor follows person'),
 ('overlap','red valve indicates blue valve'),('overlap','blue valve indicates red valve'),
 ('overlap','archive new york status'),('single','archive new jersey status'),
 ('multilingual','archive 猫 follows 狗'),('multilingual','archive 狗 follows 猫'),
 ('unicode','archive café follows café'),('unicode','archive café follows café'),
 ('unknown','archive dancer follows baker'),('unknown','archive contractor status'),
 ('single','ARCHIVE Doctor STATUS'),('overlap','archive red valve status'),
 ('boundary','archive doctoring status'),('boundary','archive doctor-pilot status'),
 ('single','archive 猫 status'),('single','archive 狗 status'),
)
TRAIN_IDX=(0,2,3,6,8,10,14,16,18,24,25)
