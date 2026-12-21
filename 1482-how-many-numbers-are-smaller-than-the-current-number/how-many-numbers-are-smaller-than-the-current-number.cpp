class Solution {
    // [8,1,2,2,3]
public:
    vector<int> smallerNumbersThanCurrent(vector<int>& nums) {
        vector<int> temp(nums);
        sort(temp.begin(), temp.end()); // [1,2,2,3,8]

        unordered_map<int, int> mp;
        for (int i = 0; i < temp.size(); i++) {
            if (!mp.contains(temp[i])) {
                mp[temp[i]] = i; // {1:0, 2:1, 3:2, 8:4}
            }
        }

        vector<int> ans;
        for (int i = 0; i < nums.size(); i++) {
            ans.push_back(mp[nums[i]]); // mp[8]:4, mp[1]:0, mp[2]:1, mp[2]:1, mp[3]:2
        }

        return ans; // [4,0,1,1,2]
    }
};