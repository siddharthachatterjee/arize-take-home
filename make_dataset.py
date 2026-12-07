"""Generate a curated, reproducible Originle CSV. Facts are manually assembled; clues are templated.
Do not mistake progressive template slots for empirically calibrated clue difficulty.
"""
import csv, pathlib, re
BASE=pathlib.Path(__file__).parent
# country | region | geography | culture/history | landmark/natural feature | capital
FACTS='''
Argentina|South America|It extends from subtropical plains to cold southern Patagonia|Tango and gaucho traditions are internationally associated with it|The Perito Moreno Glacier is a major attraction|Buenos Aires
Australia|Oceania|A vast interior is bordered by populated coastal regions|Aboriginal and Torres Strait Islander cultures have deep histories here|The Great Barrier Reef lies off its northeastern coast|Canberra
Austria|Central Europe|Much of the country lies within the Alps|It has a major classical music heritage|The Schönbrunn Palace stands in its largest city|Vienna
Bangladesh|South Asia|Its low-lying terrain is shaped by large river deltas|Bengali is its principal language|The Sundarbans mangrove forest extends into its southwest|Dhaka
Belgium|Western Europe|It borders the North Sea and several neighboring countries|Dutch and French are among its official languages|The Atomium is a famous landmark|Brussels
Bhutan|South Asia|This landlocked state lies in the eastern Himalayas|It is associated with the Gross National Happiness development philosophy|The Tiger's Nest monastery is perched on a cliff|Thimphu
Botswana|Southern Africa|Much of its land is covered by the Kalahari|It is known for wildlife conservation and safari tourism|The Okavango Delta lies in its northwest|Gaborone
Brazil|South America|Its immense territory includes rainforest and savanna|Portuguese is the dominant language|The Christ the Redeemer statue overlooks its best-known coastal city|Brasília
Bulgaria|Southeastern Europe|It lies between the Danube and the Balkan Mountains|Cyrillic script is used for its national language|The Rila Monastery is a celebrated historic site|Sofia
Cambodia|Southeast Asia|A major river system flows through its lowlands|The Khmer Empire left a major architectural legacy|Angkor Wat is located here|Phnom Penh
Cameroon|Central Africa|It has coastal lowlands and volcanic highlands|Both French and English are official languages|A high active volcano rises near its southwest coast|Yaoundé
Canada|North America|Much of the northern territory has subarctic or Arctic climates|English and French are official languages federally|Niagara Falls straddles its border with a neighbor|Ottawa
Colombia|South America|The Andes and tropical lowlands shape its terrain|It is associated with coffee-growing highlands|The walled historic center of Cartagena is famous|Bogotá
Costa Rica|Central America|It has both Pacific and Caribbean coastlines|It abolished its standing army in 1948|Monteverde cloud forests are a major attraction|San José
Croatia|Southeastern Europe|Its coastline follows the eastern Adriatic Sea|It has historic towns influenced by Mediterranean trade|Dubrovnik's walled old town is here|Zagreb
Czechia|Central Europe|Its territory includes the regions of Bohemia and Moravia|It has an extensive brewing and architectural history|Charles Bridge crosses a river in its largest city|Prague
Denmark|Northern Europe|It includes a peninsula and many islands|It is associated with the concept of hygge|The Little Mermaid statue is a recognizable landmark|Copenhagen
Dominican Republic|Caribbean|It shares a large Caribbean island with another country|Merengue and bachata developed here|Pico Duarte is the Caribbean's highest peak|Santo Domingo
Ecuador|South America|The equator crosses its mainland territory|Its national heritage reflects both Andean and coastal cultures|The Galápagos Islands belong to it|Quito
Egypt|Northeast Africa|A major river valley cuts through surrounding desert|Ancient pharaonic civilization flourished here|The Great Pyramid of Giza is located here|Cairo
Estonia|Northern Europe|It lies on the eastern coast of the Baltic Sea|It is noted for extensive digital public services|Its medieval old town is a UNESCO World Heritage site|Tallinn
Ethiopia|East Africa|Much of it occupies highlands on the Horn of Africa|It has its own distinctive calendar and long written traditions|The rock-hewn churches of Lalibela are here|Addis Ababa
Finland|Northern Europe|Its landscape contains thousands of lakes and forests|Sauna culture is an important tradition|Lapland in its north is a popular aurora destination|Helsinki
France|Western Europe|It has Atlantic and Mediterranean coasts|Its cuisine and art have had global influence|The Eiffel Tower is here|Paris
Georgia|Caucasus|It lies at the intersection of Europe and Asia near the Black Sea|Its polyphonic singing and winemaking traditions are well known|The Gergeti Trinity Church is beneath Mount Kazbek|Tbilisi
Germany|Central Europe|The Rhine and other major rivers traverse it|It is historically associated with composers and industrial engineering|Neuschwanstein Castle is in its south|Berlin
Ghana|West Africa|Its southern boundary meets the Gulf of Guinea|It was among the first sub-Saharan African countries to achieve independence from colonial rule|Cape Coast Castle is on its shoreline|Accra
Greece|Southeastern Europe|Its mainland is bordered by many Aegean and Ionian islands|Ancient city-states profoundly influenced philosophy and politics|The Acropolis overlooks its capital|Athens
Guatemala|Central America|Its highlands contain volcanoes and lakes|Many Indigenous Maya languages are spoken here|The ancient Maya city of Tikal is here|Guatemala City
Hungary|Central Europe|The Danube flows through its central plains|Its language is not part of the Indo-European family|The Parliament building sits along the Danube|Budapest
India|South Asia|It spans deserts mountains coastal plains and river valleys|It has many major languages and diverse religious traditions|The Taj Mahal is located here|New Delhi
Indonesia|Southeast Asia|It is an archipelago stretching across the equator|Its many islands contain hundreds of languages|Borobudur and Bali are internationally known|Jakarta
Iran|West Asia|It includes high plateaus and mountain ranges|Persian is the predominant national language|Persepolis is an ancient ceremonial site here|Tehran
Ireland|Northwestern Europe|Its western coasts face the Atlantic|Gaelic traditions and literary history are prominent|The Cliffs of Moher rise above the ocean|Dublin
Israel|Middle East|Its geography includes Mediterranean coast and arid southern regions|Hebrew is a primary official language|The Dead Sea lies along part of its eastern boundary|Jerusalem
Italy|Southern Europe|It is a peninsula extending into the Mediterranean|Renaissance art and Roman history are central to its heritage|The Colosseum is found here|Rome
Jordan|Middle East|Much of its territory is arid plateau and desert|It preserves sites from Nabataean and Roman history|Petra is a rock-cut archaeological city here|Amman
Kazakhstan|Central Asia|Large grasslands stretch across its territory|Its history includes nomadic steppe cultures|Charyn Canyon is a well-known natural landmark|Astana
Laos|Southeast Asia|It is a landlocked country along the Mekong basin|Theravada Buddhist temples are common|Kuang Si Falls is near a historic royal town|Vientiane
Latvia|Northern Europe|It has a Baltic Sea coastline and extensive forests|Its national identity includes a major choral-singing tradition|Its capital is known for Art Nouveau architecture|Riga
Lebanon|Middle East|Mountains rise close to its Mediterranean coast|Its cuisine includes dishes such as tabbouleh|The ancient ruins of Baalbek are here|Beirut
Lithuania|Northern Europe|It borders the southeastern Baltic Sea|It was historically part of a large European grand duchy|The Hill of Crosses is a pilgrimage site|Vilnius
Luxembourg|Western Europe|It is a small landlocked country|Luxembourgish French and German are used in public life|The Bock Casemates are historic fortifications|Luxembourg
Madagascar|East Africa|It is a large island off Africa's southeastern coast|Its wildlife includes many endemic lemurs|The Avenue of the Baobabs is here|Antananarivo
Malaysia|Southeast Asia|Its territory is divided between a peninsula and the island of Borneo|Malay is the national language|The Petronas Towers are located here|Kuala Lumpur
Malta|Southern Europe|It is an island state in the central Mediterranean|Its architecture bears influences from the Knights Hospitaller|The prehistoric temples of Ħaġar Qim are here|Valletta
Mexico|North America|It has a Pacific coast and an extensive gulf coastline|Its national cuisine includes maize-based dishes|Chichén Itzá is an ancient Maya city here|Mexico City
Namibia|Southern Africa|Its western margin is lined by the Atlantic|Its desert regions contain exceptionally old dune systems|Sossusvlei is famous for towering red dunes|Windhoek
Netherlands|Western Europe|Much of its low-lying land is protected by dikes|Cycling and historic canal cities are major cultural features|The windmills at Kinderdijk are a historic site|Amsterdam
Nigeria|West Africa|It includes savanna tropical forest and Atlantic coastline|It is home to major film and music industries|Zuma Rock is near its federal capital|Abuja
Norway|Northern Europe|Deep glacial fjords indent its coastline|Its seafaring history includes the Viking era|Geirangerfjord is a famous scenic destination|Oslo
Oman|Arabian Peninsula|Its terrain includes desert mountains and long coastlines|Maritime trade historically connected it to East Africa and India|The Sultan Qaboos Grand Mosque is located here|Muscat
Pakistan|South Asia|Its northern regions include extremely high mountains|Urdu is the national language|K2 stands near its northern border|Islamabad
Panama|Central America|Its narrow territory connects two larger landmasses|It is a global maritime transit hub|A canal connects the Atlantic and Pacific Oceans here|Panama City
Paraguay|South America|It is landlocked and crossed by major river systems|Spanish and Guaraní are official languages|The Itaipú Dam lies on its eastern border|Asunción
Philippines|Southeast Asia|It is an archipelago in the western Pacific|Filipino and English are official languages|The Chocolate Hills lie on Bohol island|Manila
Poland|Central Europe|Its northern boundary meets the Baltic Sea|Its history includes the Solidarity movement|The Wieliczka Salt Mine is a famous historic site|Warsaw
Romania|Southeastern Europe|The Carpathian Mountains arc across its center|Its language belongs to the Romance family|Bran Castle is widely known in Transylvania|Bucharest
Rwanda|East Africa|It is a small landlocked state with mountainous landscapes|Kinyarwanda is widely spoken|Volcanoes National Park is known for mountain gorillas|Kigali
Saudi Arabia|Arabian Peninsula|Most of its land area is desert|It contains Islam's two holiest cities|The ancient Nabataean site Hegra is located here|Riyadh
Senegal|West Africa|Its westernmost areas face the Atlantic Ocean|Wolof is widely spoken|Gorée Island is near its principal city|Dakar
Serbia|Southeastern Europe|It is a landlocked country crossed by the Danube|Its language is written in both Cyrillic and Latin scripts|Belgrade Fortress overlooks the confluence of two rivers|Belgrade
Singapore|Southeast Asia|It is a small island city-state|It has four official languages|Gardens by the Bay is a famous attraction|Singapore
Slovakia|Central Europe|Its northern regions include the High Tatras|Its language is a West Slavic language|Spiš Castle is one of its notable historic sites|Bratislava
Slovenia|Central Europe|It has a small Adriatic coastline and alpine landscapes|It is known for forests and outdoor recreation|Lake Bled is a famous scenic landmark|Ljubljana
South Africa|Southern Africa|Its landscapes range from high grasslands to coastlines|It has eleven official languages|Table Mountain overlooks a major coastal city|Pretoria
South Korea|East Asia|It occupies the southern portion of a peninsula|K-pop and contemporary technology are major cultural exports|Gyeongbokgung Palace is located here|Seoul
Spain|Southwestern Europe|It occupies much of the Iberian Peninsula|Flamenco is associated with its southern regions|The Sagrada Família stands in Barcelona|Madrid
Sri Lanka|South Asia|It is an island south of the Indian subcontinent|Sinhala and Tamil are official languages|The ancient Sigiriya rock fortress is here|Sri Jayawardenepura Kotte
Sweden|Northern Europe|Its landscape contains extensive forests and lakes|It is known for Scandinavian design and pop music|The Vasa Museum is in its capital|Stockholm
Switzerland|Central Europe|Alpine peaks cover a large share of its territory|Four national languages are recognized|The Matterhorn is one of its best-known mountains|Bern
Tanzania|East Africa|Its coastline faces the Indian Ocean|Swahili is widely spoken|Mount Kilimanjaro is located here|Dodoma
Thailand|Southeast Asia|It extends from northern mountains to a southern peninsula|Theravada Buddhism has a major cultural influence|Wat Arun is a riverside temple in its capital|Bangkok
Tunisia|North Africa|Its northern edge meets the Mediterranean Sea|Its ancient history includes Phoenician and Roman influences|The ruins of Carthage are here|Tunis
Turkey|Europe and West Asia|It spans territory on both sides of the Bosporus|Its Ottoman heritage remains influential|Hagia Sophia stands in Istanbul|Ankara
Uganda|East Africa|It lies in the African Great Lakes region|Numerous languages are spoken across its regions|Bwindi Impenetrable National Park is home to mountain gorillas|Kampala
Ukraine|Eastern Europe|Much of its territory is broad agricultural plain|It has a prominent tradition of folk embroidery|Saint Sophia Cathedral is a landmark in its capital|Kyiv
United Kingdom|Northwestern Europe|It occupies a group of islands off continental Europe|It is known for parliamentary institutions and a global literary heritage|Big Ben is a nickname associated with a famous clock tower|London
United States|North America|Its geography spans Arctic to subtropical climates|Its cultural exports include Hollywood film and jazz|The Grand Canyon is located here|Washington DC
Uruguay|South America|It has Atlantic beaches and grassland interior|Mate drinking and football are widespread traditions|Punta del Este is a famous resort city|Montevideo
Uzbekistan|Central Asia|It is a doubly landlocked country|Silk Road trading cities played a major historical role|Registan Square is in Samarkand|Tashkent
Venezuela|South America|It has Caribbean coastline and tropical inland regions|Its name is associated with a major oil-producing economy|Angel Falls is the world's tallest uninterrupted waterfall|Caracas
Zambia|Southern Africa|It is landlocked and contains extensive plateau|Copper mining is an important part of its economy|Victoria Falls lies along its border with Zimbabwe|Lusaka
Zimbabwe|Southern Africa|It is landlocked and contains highveld plateau|Its history includes a medieval kingdom known for elaborate stonework|Monumental stone ruins near Masvingo are a major archaeological site|Harare
'''

def main():
    src=BASE/'countries_original_12.csv'
    with src.open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    fields=list(rows[0]); seen={r['id'] for r in rows}
    for line in FACTS.strip().splitlines():
        vals=line.strip().split('|')
        assert len(vals)==6,(line,len(vals))
        country,region,geography,culture,landmark,capital=vals
        slug=re.sub(r'[^a-z0-9]+','_',country.lower()).strip('_')
        assert slug not in seen,slug
        seen.add(slug)
        clues=[f'This country is located in {region}.',geography+'.',culture+'.',landmark+'.',f'Its capital is {capital}.']
        # Avoid revealing country name within a clue. Names like Singapore are inherently same as the capital;
        # replace this with a final uniquely identifying clue but note that leakage is intentional in clue 5.
        row={'id':slug,'input':clues[0],'output':country,'country':country,
             **{f'clue_{i}':v for i,v in enumerate(clues,1)},'aliases':''}
        rows.append(row)
    with (BASE/'countries.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    print(len(rows),'countries',len(seen),'unique ids')
if __name__=='__main__':main()
