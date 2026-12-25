"""Create a SAMPLE data.joblib for the Weaviate lab.

This is NOT the course's original dataset. It has the same columns, so the
notebook runs the same way, but the places and text are written for practice.

Run:  python make_sample_data.py
"""
from datetime import datetime, timezone
import joblib

# (place, state, description, best_season_to_visit, attractions, budget, user_ratings, last_updated)
PLACES = [
    ("Manali", "Himachal Pradesh", "A mountain town surrounded by snow-capped peaks, pine forests and the Beas river. Popular for snow sports in winter and trekking in summer.", "Winter", "Solang Valley skiing, Rohtang Pass, Hadimba Temple, Old Manali cafes, river rafting", "Moderate", 4.6, "2024-11-10"),
    ("Shimla", "Himachal Pradesh", "A colonial-era hill station with toy train rides, a lively Mall Road and views of the Himalayas. Snowfall makes it busy in December and January.", "Winter", "Mall Road, Kalka-Shimla toy train, Jakhoo Temple, Kufri ice skating", "Moderate", 4.3, "2024-10-02"),
    ("Kasol", "Himachal Pradesh", "A small backpacker village in the Parvati valley known for cheap guesthouses, Israeli food and easy treks.", "Summer", "Kheerganga trek, Manikaran Gurudwara, riverside cafes, Tosh village", "Low", 4.4, "2024-08-21"),
    ("Auli", "Uttarakhand", "One of India's best skiing destinations, with long slopes, a cable car and views of Nanda Devi.", "Winter", "Skiing, Auli ropeway, Gorson Bugyal meadow, artificial lake", "Moderate", 4.5, "2024-12-01"),
    ("Rishikesh", "Uttarakhand", "The yoga capital of the world on the banks of the Ganges, famous for river rafting, bungee jumping and evening aarti.", "Spring", "White water rafting, Laxman Jhula, Ganga Aarti, bungee jumping, yoga ashrams", "Low", 4.7, "2024-09-14"),
    ("Nainital", "Uttarakhand", "A lake town in the Kumaon hills with boating, a cable car and pleasant weather for most of the year.", "Summer", "Naini Lake boating, Snow View Point, Mall Road, Tiffin Top", "Moderate", 4.2, "2024-07-30"),
    ("Mussoorie", "Uttarakhand", "The 'Queen of the Hills', a hill station with waterfalls, colonial buildings and a busy promenade.", "Summer", "Kempty Falls, Gun Hill, Camel's Back Road, Lal Tibba", "Moderate", 4.1, "2024-06-18"),
    ("Leh", "Ladakh", "A high-altitude desert with Buddhist monasteries, blue lakes and some of the highest motorable roads in the world.", "Summer", "Pangong Lake, Khardung La pass, Shanti Stupa, Thiksey Monastery, Nubra Valley camel rides", "High", 4.8, "2024-08-05"),
    ("Gulmarg", "Jammu and Kashmir", "A meadow resort that turns into a ski paradise in winter, home to one of the highest cable cars in Asia.", "Winter", "Gulmarg Gondola, skiing, snowboarding, Alpather Lake, golf course", "High", 4.7, "2024-12-12"),
    ("Srinagar", "Jammu and Kashmir", "A city of lakes and Mughal gardens where you can stay on a traditional houseboat on Dal Lake.", "Spring", "Dal Lake shikara ride, houseboats, Shalimar Bagh, Tulip Garden, floating market", "Moderate", 4.6, "2024-04-09"),
    ("Goa", "Goa", "India's beach state, famous for nightlife, water sports, seafood and Portuguese churches. Cool, dry winters are peak season.", "Winter", "Baga Beach, Calangute, water sports, night markets, Basilica of Bom Jesus, beach parties", "Moderate", 4.5, "2024-12-20"),
    ("Gokarna", "Karnataka", "A quiet temple town with clean beaches and cheap beach huts, a calmer alternative to Goa.", "Winter", "Om Beach, Half Moon Beach, beach trekking, Mahabaleshwar Temple", "Low", 4.4, "2024-11-25"),
    ("Hampi", "Karnataka", "A UNESCO World Heritage site full of ruined temples and giant boulders, loved by backpackers on a budget.", "Winter", "Virupaksha Temple, Vittala Temple stone chariot, bouldering, coracle rides, sunset at Hemakuta Hill", "Low", 4.7, "2024-01-15"),
    ("Coorg", "Karnataka", "The 'Scotland of India', with misty hills, coffee plantations and waterfalls.", "Monsoon", "Coffee plantation tours, Abbey Falls, Dubare Elephant Camp, Raja's Seat", "Moderate", 4.4, "2024-07-11"),
    ("Mysore", "Karnataka", "A royal city known for its grand palace, silk, sandalwood and the Dasara festival.", "Autumn", "Mysore Palace, Chamundi Hills, Brindavan Gardens, Devaraja Market", "Low", 4.3, "2024-10-08"),
    ("Munnar", "Kerala", "A hill station covered in tea gardens, with cool weather, waterfalls and wildlife.", "Winter", "Tea museum, Eravikulam National Park, Mattupetty Dam, Top Station", "Moderate", 4.6, "2024-02-03"),
    ("Alleppey", "Kerala", "The 'Venice of the East', famous for overnight houseboat cruises on peaceful backwaters.", "Winter", "Houseboat cruise, backwater canoeing, Alappuzha Beach, snake boat races", "Moderate", 4.5, "2024-01-22"),
    ("Varkala", "Kerala", "A cliff-top beach town with cafes, yoga and natural springs, cheaper than most beach destinations.", "Winter", "Varkala Cliff, Papanasam Beach, surfing lessons, Ayurvedic massage", "Low", 4.4, "2024-12-05"),
    ("Pondicherry", "Puducherry", "A former French colony with pastel streets, French cafes and calm beaches.", "Winter", "French Quarter, Promenade Beach, Auroville, Paradise Beach, scuba diving", "Moderate", 4.3, "2024-11-18"),
    ("Ooty", "Tamil Nadu", "A classic hill station in the Nilgiris with a heritage mountain railway and botanical gardens.", "Summer", "Nilgiri Mountain Railway, Botanical Garden, Ooty Lake, Doddabetta Peak", "Moderate", 4.1, "2024-05-12"),
    ("Kodaikanal", "Tamil Nadu", "The 'Princess of Hill Stations', with a star-shaped lake, forests and cool weather.", "Summer", "Kodai Lake cycling, Coaker's Walk, Pillar Rocks, Bryant Park", "Low", 4.2, "2024-04-27"),
    ("Madurai", "Tamil Nadu", "One of India's oldest cities, built around the huge, colourful Meenakshi Temple.", "Winter", "Meenakshi Amman Temple, Thirumalai Nayakkar Palace, temple street food", "Low", 4.4, "2024-01-30"),
    ("Jaipur", "Rajasthan", "The Pink City, full of forts, palaces and bazaars. Pleasant winters are the best time to explore.", "Winter", "Amber Fort, Hawa Mahal, City Palace, Nahargarh Fort, elephant rides, bazaar shopping", "Moderate", 4.6, "2024-12-15"),
    ("Udaipur", "Rajasthan", "The City of Lakes, known for romantic palaces, boat rides and sunsets.", "Winter", "City Palace, Lake Pichola boat ride, Jag Mandir, Sajjangarh Monsoon Palace", "High", 4.7, "2024-11-29"),
    ("Jaisalmer", "Rajasthan", "The Golden City at the edge of the Thar Desert, with a living fort and desert camps.", "Winter", "Jaisalmer Fort, Sam Sand Dunes camel safari, desert camping, Patwon ki Haveli", "Moderate", 4.6, "2024-12-08"),
    ("Pushkar", "Rajasthan", "A small holy town with a sacred lake, a rare Brahma temple and a famous camel fair.", "Autumn", "Pushkar Lake, Brahma Temple, Pushkar Camel Fair, rooftop cafes", "Low", 4.3, "2024-11-02"),
    ("Mount Abu", "Rajasthan", "Rajasthan's only hill station, with a lake, marble temples and cool weather.", "Summer", "Dilwara Temples, Nakki Lake, Guru Shikhar, sunset point", "Low", 4.0, "2024-05-20"),
    ("Agra", "Uttar Pradesh", "Home of the Taj Mahal, one of the seven wonders of the world, and other Mughal monuments.", "Winter", "Taj Mahal, Agra Fort, Fatehpur Sikri, Mehtab Bagh", "Moderate", 4.5, "2024-02-14"),
    ("Varanasi", "Uttar Pradesh", "One of the world's oldest living cities, on the banks of the Ganges, famous for its ghats and spiritual life.", "Winter", "Ganga Aarti at Dashashwamedh Ghat, sunrise boat ride, Kashi Vishwanath Temple, Sarnath", "Low", 4.6, "2024-01-08"),
    ("Darjeeling", "West Bengal", "A Himalayan hill town famous for tea, a UNESCO toy train and sunrise views of Kanchenjunga.", "Spring", "Tiger Hill sunrise, Darjeeling Himalayan Railway, tea estates, Batasia Loop", "Moderate", 4.4, "2024-03-25"),
    ("Kolkata", "West Bengal", "A cultural city of literature, sweets, colonial buildings and the Durga Puja festival.", "Winter", "Victoria Memorial, Howrah Bridge, Durga Puja, street food, Park Street", "Low", 4.3, "2024-10-20"),
    ("Gangtok", "Sikkim", "A clean, friendly mountain capital with monasteries and access to high lakes and passes.", "Spring", "Tsomgo Lake, Nathula Pass, Rumtek Monastery, MG Marg, cable car", "Moderate", 4.5, "2024-04-15"),
    ("Shillong", "Meghalaya", "The 'Scotland of the East', with rolling hills, waterfalls and a strong music scene.", "Autumn", "Elephant Falls, Umiam Lake, Laitlum Canyons, live music cafes", "Low", 4.4, "2024-10-11"),
    ("Cherrapunji", "Meghalaya", "One of the wettest places on Earth, famous for living root bridges and huge waterfalls.", "Monsoon", "Double Decker Living Root Bridge, Nohkalikai Falls, Mawsmai Cave, Seven Sisters Falls", "Low", 4.6, "2024-07-19"),
    ("Kaziranga", "Assam", "A national park that is home to two-thirds of the world's one-horned rhinoceroses.", "Winter", "Jeep safari, elephant safari, rhino spotting, bird watching", "Moderate", 4.5, "2024-02-22"),
    ("Tawang", "Arunachal Pradesh", "A remote mountain town near the Tibetan border with a giant monastery and frozen lakes.", "Autumn", "Tawang Monastery, Sela Pass, Madhuri Lake, war memorial", "Moderate", 4.6, "2024-10-30"),
    ("Andaman Islands", "Andaman and Nicobar Islands", "Tropical islands with white sand beaches, coral reefs and some of India's best scuba diving.", "Winter", "Radhanagar Beach, scuba diving at Havelock, Cellular Jail, snorkelling, glass-bottom boats", "High", 4.8, "2024-01-05"),
    ("Mumbai", "Maharashtra", "India's fast-paced financial capital and home of Bollywood, with sea-facing promenades and famous street food.", "Winter", "Gateway of India, Marine Drive, Elephanta Caves, Bollywood studio tour, street food", "High", 4.3, "2024-12-18"),
    ("Lonavala", "Maharashtra", "A quick weekend hill getaway near Mumbai and Pune, greenest during the monsoon.", "Monsoon", "Tiger's Leap, Bhushi Dam, Karla Caves, chikki shopping", "Low", 4.0, "2024-08-12"),
    ("Rann of Kutch", "Gujarat", "A huge white salt desert that hosts the Rann Utsav festival under the full moon.", "Winter", "White Rann at full moon, Rann Utsav, Kalo Dungar, handicraft villages", "Moderate", 4.5, "2024-12-28"),
    ("Khajuraho", "Madhya Pradesh", "Famous for its finely carved thousand-year-old temples, a UNESCO World Heritage site.", "Winter", "Western Group of Temples, light and sound show, Panna National Park", "Low", 4.3, "2024-02-10"),
    ("Spiti Valley", "Himachal Pradesh", "A cold desert valley with ancient monasteries, tiny villages and wild, empty landscapes.", "Summer", "Key Monastery, Chandratal Lake, Kibber village, fossil hunting at Langza", "Moderate", 4.7, "2024-07-04"),
]

KEYS = ["place", "state", "description", "best_season_to_visit",
        "attractions", "budget", "user_ratings", "last_updated"]


def build():
    data = []
    for row in PLACES:
        item = dict(zip(KEYS, row))
        # Weaviate DATE properties need a timezone-aware datetime
        item["last_updated"] = datetime.strptime(item["last_updated"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        data.append(item)
    return data


if __name__ == "__main__":
    data = build()
    joblib.dump(data, "data.joblib")
    print(f"Saved data.joblib with {len(data)} places.")
