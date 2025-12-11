import json
import os
from collections import OrderedDict

def combine_json_files():
    main_file_path = ''
    
    secondary_file_paths = [
        '',
        '',
        '',
        '',
        '',
        '',
    ]
    
    output_file_path = ''

    print("Starting to combine JSON files...")

    try:
        with open(main_file_path, 'r', encoding='utf-8') as f:
            main_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Main file not found -> {main_file_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not parse JSON in the main file -> {main_file_path}")
        return

    secondary_data_maps = []
    for path in secondary_file_paths:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data_list = json.load(f)
                id_map = {item['id']: item for item in data_list}
                secondary_data_maps.append(id_map)
                print(f"Successfully loaded and processed file: {os.path.basename(path)}")
        except FileNotFoundError:
            print(f"Error: Secondary file not found -> {path}")
            return
        except json.JSONDecodeError:
            print(f"Error: Could not parse JSON in the secondary file -> {path}")
            return
        except KeyError:
            print(f"Error: Some entries in file {path} are missing the 'id' key")
            return

    combined_data = []
    for main_item in main_data:
        current_id = main_item.get("id")
        if current_id is None:
            print(f"Warning: An entry in the main file is missing an 'id', skipping: {main_item}")
            continue

        new_item = OrderedDict([
            ("id", main_item.get("id")),
            ("prompt", main_item.get("prompt")),
            ("subset", main_item.get("subset")),
            ("responses", [])
        ])

        response_id_counter = 1
        
        for id_map in secondary_data_maps:
            if current_id in id_map:
                secondary_item = id_map[current_id]
                
                response_item = OrderedDict([
                    ("response_id", response_id_counter),
                    ("response_content", secondary_item.get("response_content")),
                    ("model", secondary_item.get("model"))
                ])
                
                new_item["responses"].append(response_item)
                response_id_counter += 1
            else:
                print(f"Warning: Entry with id {current_id} not found in one of the secondary files.")

        combined_data.append(new_item)

    try:
        output_dir = os.path.dirname(output_file_path)
        if output_dir:
             os.makedirs(output_dir, exist_ok=True)
             
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(combined_data, f, indent=4, ensure_ascii=False)
        
        print("\nCombination complete!")
        print(f"Data successfully written to: {output_file_path}")

    except IOError as e:
        print(f"Error: Failed to write to the output file -> {output_file_path}: {e}")


if __name__ == '__main__':
    combine_json_files()